"""Frozen campaigns, isolated GPU jobs and an append-only experiment history."""

import fcntl
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from dramatist.common.records import digest, save

from .scoring import compare_probe, compare_profile, require, score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASELINE = HERE / "baseline.py"
GIB = 2**30


def protocol():
    protected = [
        *HERE.glob("*.py"),
        *(ROOT / "dramatist/training").glob("*.py"),
        *(ROOT / "dramatist/models/olmicro").glob("*.py"),
        ROOT / "dramatist/simulation/experience.py",
        HERE.parent / "journal.py",
    ]
    return {
        "files": {str(p.relative_to(ROOT)): digest(p) for p in protected},
        "python": platform.python_version(),
        "system": platform.platform(),
        "versions": {p: version(p) for p in ("mlx", "mlx-lm", "numpy", "tokenizers")},
    }


def init(folder, minutes):
    require(minutes > 0, "Budget must be positive")
    plan = {
        "protocol": protocol(),
        "deadline": time.time() + minutes * 60,
        "seed": secrets.randbits(30),
        "minutes": minutes,
    }
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "trials").mkdir()
    shutil.copyfile(BASELINE, folder / "candidate.py")
    save(folder / "plan.json", plan)


def read(path):
    return json.loads(path.read_text())


def history(folder):
    records = []
    for trial in sorted((folder / "trials").iterdir()):
        request = trial / "request.json"
        if not request.is_file():
            continue
        record = read(request)
        result = trial / "result.json"
        record.update(read(result) if result.is_file() else {"verdict": "interrupted"})
        records.append(record)
    return records


def leader(folder, records):
    for record in reversed(records):
        if record["verdict"] == "keep":
            path = folder / "trials" / record["id"] / "candidate.py"
            require(digest(path) == record["candidate"], "Leader source changed")
            return path
    return BASELINE


def health(folder):
    """Monitor both output and macOS swap volumes. Fail closed for missing swap telemetry."""
    free = min(shutil.disk_usage(p).free for p in (folder, "/"))
    swap = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([\d.]+)([KMG])", swap)
    require(match, "Cannot read swap usage")
    used = int(float(match[1]) * 1024 ** (" KMG".index(match[2])))
    thermal = subprocess.check_output(["/usr/bin/pmset", "-g", "therm"], text=True)
    throttled = any(
        int(v) < 100 for v in re.findall(r"(?:CPU|GPU)_Speed_Limit\s*=\s*(\d+)", thermal)
    )
    return free, used, throttled


def run_worker(trial, plan, name, job, source, output, seed, **options):
    full = job in ("screen", "confirm") or options.get("length", 0) > 8192
    free, swap, hot = health(trial)
    minimum = 6 if full else 1
    require(free >= minimum * GIB, f"Need {minimum} GiB free for {job} (swap and output)")
    require(not hot, "System reports thermal throttling")
    budget = {"check": 120, "profile": 600, "screen": 1200, "confirm": 2400}[job]
    deadline = min(time.time() + budget, plan["deadline"])
    require(time.time() < deadline, "Campaign budget exhausted")
    spec = dict(
        job=job, source=str(source) if source else None, seed=seed, output=str(output), **options
    )
    command = [sys.executable, "-B", "-m", "experiments.one.autoresearch.worker", json.dumps(spec)]
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "TMPDIR", "HF_HOME", "HF_HUB_CACHE")
        if k in os.environ
    }
    env.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", PYTHONNOUSERSITE="1")
    log = trial / (name + ".log")
    maximum = swap
    print(f"{trial.name} {name}", flush=True)
    with log.open("x") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                require(time.time() < deadline, "Time budget exhausted")
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                available, current, hot = health(trial)
                free, maximum = min(free, available), max(maximum, current)
                require(free >= 768 * 2**20, "Low disk space, stopped worker")
                require(not hot, "Thermal throttling during benchmark")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    require(time.time() < deadline, "Time budget exhausted")
    require(proc.returncode == 0, f"Worker failed, see {log}")
    result = read(output)
    result.update(min_free=free, swap_growth=maximum - swap)
    save(output, result)
    return result


def evaluate(plan, trial, request, incumbent):
    job = request["job"]
    candidate = trial / "candidate.py"
    seed = request["probe_seed"]
    with tempfile.TemporaryDirectory(dir=trial) as temp:
        files = []
        for name, source in (("reference", None), ("candidate", candidate)):
            output = Path(temp) / (name + ".json")
            run_worker(trial, plan, "probe-" + name, "check", source, output, seed)
            files.append(output.with_suffix(".npz"))
        errors = compare_probe(*files)
        save(trial / "errors.json", errors)
    if job == "check":
        return {"verdict": "pass", "errors": errors}
    runs = []
    for i, arm in enumerate("ABBA" if job == "confirm" else "AB"):
        name = f"{i}-{arm}"
        source = candidate if arm == "B" else incumbent
        expected = request["candidate" if arm == "B" else "parent"]
        require(digest(source) == expected, "Trial source changed")
        options = {"kind": request["kind"], "length": request["length"]} if job == "profile" else {}
        runs.append(
            run_worker(
                trial,
                plan,
                name,
                job,
                source,
                trial / (name + ".json"),
                plan["seed"] + (10 if job == "confirm" else 0),
                **options,
            )
        )
    if job == "profile":
        return dict(verdict="profiled", **compare_profile(*runs))
    return score(runs)


def run(folder, args):
    # One benchmark process across all campaigns on this Mac user account.
    lock = Path(tempfile.gettempdir()) / f"one-metal-{os.getuid()}.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(folder / "plan.json")
        require(
            plan["protocol"] == protocol(), "Evaluator or environment changed. Start a new campaign"
        )
        records = history(folder)
        incumbent = leader(folder, records)
        path = folder / "candidate.py"
        require(path.is_file() and not path.is_symlink(), "Supply a regular candidate.py")
        parent, key = digest(incumbent), digest(path)
        prior = [r for r in records if r["candidate"] == key and r["parent"] == parent]
        if args.job in ("screen", "confirm"):
            require(key != parent, "Candidate identical to the leader")
            wanted = "profiled" if args.job == "screen" else "promising"
            require(
                any(r["verdict"] == wanted for r in prior),
                f"Need a {wanted} trial of these sources",
            )
        require(time.time() < plan["deadline"], "Campaign budget exhausted")
        trial = folder / "trials" / str(time.time_ns())
        trial.mkdir()
        shutil.copyfile(path, trial / "candidate.py")
        request = {
            "id": trial.name,
            "parent": parent,
            "candidate": key,
            "job": args.job,
            "hypothesis": args.hypothesis,
            "prediction": args.prediction,
            "probe_seed": secrets.randbits(30),
            "started": time.time(),
        }
        if args.job == "profile":
            request.update(kind=args.kind, length=args.length)
        save(trial / "request.json", request)
        try:
            require(digest(trial / "candidate.py") == key, "Candidate changed while snapshotting")
            result = evaluate(plan, trial, request, incumbent)
            require(
                plan["protocol"] == protocol()
                and digest(incumbent) == parent
                and digest(trial / "candidate.py") == key,
                "Sources changed during trial",
            )
        except (Exception, KeyboardInterrupt) as exc:
            save(
                trial / "result.json",
                {"verdict": "failed", "error": str(exc), "ended": time.time()},
            )
            raise
        save(trial / "result.json", dict(**result, ended=time.time()))
        return result
