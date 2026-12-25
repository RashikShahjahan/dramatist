"""Check the three saved Zero Variant B plans, then optionally train on Modal."""

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

from dramatist.common.records import digest

ROOT = Path("runs/zero-e3")
ROOT_380 = Path("runs/zero-e3-380")
SIZES = ("275m", "450m", "810m")


def fingerprint(plan):
    portable = {k: v for k, v in plan.items() if k not in {"model", "prompts"}}
    return hashlib.sha256(json.dumps(portable, sort_keys=True).encode()).hexdigest()


def preflight(sizes=SIZES, *, expanded=False):
    from dramatist.common.profiles import ROOT as project
    from dramatist.common.profiles import hashes, read_json
    from dramatist.rl import inkling, zero_group, zero_repeat

    root = ROOT_380 if expanded else ROOT
    dataset = zero_group.EXPANDED if expanded else None
    study = zero_group.study(dataset)
    expected = {}
    for size in sizes:
        data = zero_repeat.check_e3_split(size, "train", root / size / "train.json", dataset)
        plan = read_json(root / size / "variant-b/rl/plan.json")
        frozen = zero_repeat.make_plan(study, size)
        pins = zero_repeat.checkpoint(study, size).hashes()
        if (
            any(plan[k] != v for k, v in frozen.items())
            or plan["settings"]
            != dict(study["settings"], judge=inkling.MODEL, judge_url=inkling.URL)
            or plan["model_sha256"]
            != {k: pins[k] for k in ("config.json", "tokenizer.json", "model.safetensors")}
            or plan["character_sha256"] != hashes(project / "characters" / study["character"])
            or plan["prompts_sha256"] != digest(root / size / "train.json")
            or len(data["prompts"]) != sum(study["models"][size]["per_split"].values())
        ):
            raise ValueError(f"{size} plan does not match the frozen study")
        expected[size] = fingerprint(plan)
        print(size, zero_group.VERSION, plan["settings"]["steps"], "updates", expected[size])
    return expected


def check_resume(vault, step):
    if step < 1 or not (vault / "latest.safetensors").is_file():
        raise ValueError("A saved optimizer state is required for an isolated resume")
    if (vault / "complete.json").exists() or not (vault / "plan.json").is_file():
        raise ValueError("Expected an unfinished training plan")
    if json.loads((vault / "progress.json").read_text())["step"] != step:
        raise ValueError("Progress changed since the requested checkpoint")


async def worker(size, expected, resume_step="0", count="200"):
    root = ROOT_380 if count == "380" else ROOT
    from dramatist.common.profiles import read_json
    from dramatist.rl import inkling, zero_group, zero_repeat
    from dramatist.rl.planning import setup

    selection = zero_repeat.e3_selection()
    source = selection["models"][size]
    model = Path("/outputs") / source["path"]
    meta = read_json(model / "training.json")
    required = {k: selection[k] for k in ("epoch", "step", "method", "rank")}
    required.update(size=size, backend="cuda", merged=True, data_sha256=source["data_sha256"])
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError(f"Unexpected original SFT metadata for {size}")

    vault = Path("/outputs") / root / size / "variant-b/rl"
    scratch = Path("/tmp") / f"variant-b-{size}"
    resume_step = int(resume_step)
    if resume_step:
        check_resume(vault, resume_step)
    if (vault / "plan.json").exists():
        if fingerprint(read_json(vault / "plan.json")) != expected:
            raise ValueError("Refusing to resume a different study")
        if (vault / "complete.json").exists():
            print(size, "already complete")
            return
        shutil.copytree(vault, scratch, ignore=shutil.ignore_patterns("*.partial"))
        latest = scratch / "latest.safetensors"
        if resume_step:
            import mlx.core as mx

            restored = mx.load(str(latest))["optimizer.step"].item()
            if restored != resume_step:
                raise ValueError(f"Requested optimizer step {resume_step}, found {restored}")
            print(size, "verified recovery optimizer step", restored)
        snapshots = sorted(scratch.glob("state-*.safetensors"))
        if snapshots and latest.exists() and digest(snapshots[-1]) == digest(latest):
            snapshots[-1].unlink()
            snapshots[-1].hardlink_to(latest)
    args = SimpleNamespace(
        **zero_group.study(zero_group.EXPANDED if count == "380" else None)["settings"],
        model=model,
        prompts=root / size / "train.json",
        output=scratch,
        resume=(scratch / "plan.json").exists(),
        plan_only=False,
        concurrency=8,
        judge=inkling.MODEL,
        judge_url=inkling.URL,
        reward_version=zero_group.VERSION,
    )
    plan, prompts, tok = setup(args)
    if fingerprint(plan) != expected:
        raise ValueError("Remote study differs from the local plan")
    print(size, "verified epoch 3 step 522", source["model_sha256"], len(prompts), "prompts")
    await run_training(size, vault, scratch, args, plan, prompts, tok)


async def run_training(size, vault, scratch, args, plan, prompts, tok):
    """Train a verified plan, saving recoverable state and the final merged export."""
    from dramatist.common.profiles import read_json
    from dramatist.common.records import save
    from dramatist.rl import inkling, modal_scan, trainer

    modal_scan.install(read_json(args.model / "config.json")["linear_num_key_heads"])
    judge = await inkling.InklingJudge(scratch / "usage.jsonl", args.concurrency).connect()
    print(size, "connected", judge.model)
    vault.mkdir(parents=True, exist_ok=True)
    stamps = {
        src: src.stat().st_mtime_ns
        for src in scratch.iterdir()
        if src.is_file() and (vault / src.name).is_file()
    }

    def sync():
        # Keep frequent judge writes and hard links local to the container.
        for src in sorted(scratch.iterdir(), key=lambda f: f.name == "latest.safetensors"):
            if not src.is_file() or src.name.endswith((".tmp", ".tmp.safetensors")):
                continue
            stamp = src.stat().st_mtime_ns
            if stamps.get(src) != stamp:
                tmp = vault / (src.name + ".partial")
                shutil.copyfile(src, tmp)
                tmp.replace(vault / src.name)
                stamps[src] = stamp

    def progress(report):
        step = report["step"]
        with (scratch / "metrics.jsonl").open("a") as f:
            print(json.dumps(report), file=f)
        if step == plan.get("continuation", {}).get("from_step", 0) + 1 or step % 5 == 0:
            sync()
        save(vault / "progress.json", report)
        print(
            size,
            "step",
            step,
            "reward",
            report["train/reward"],
            "KL",
            report["train/kl"],
            "diversity",
            report.get("judge/diversity"),
            "tokens",
            report["train/tokens"],
        )

    sync()
    try:
        await trainer.train(args, prompts, tok, judge, plan, on_step=progress)
    finally:
        sync()
    name = f"step-{args.steps}"
    shutil.copytree(scratch / name, vault / name, dirs_exist_ok=True)
    sha = digest(scratch / name / "model.safetensors")
    if digest(vault / name / "model.safetensors") != sha:
        raise RuntimeError("Merged checkpoint failed verification")
    save(vault / "complete.json", {"size": size, "step": args.steps, "sha256": sha})
    print(size, "complete", sha)


def inference_image(modal):
    """Shared MLX runtime for the original Zero exports."""
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    deps = [
        x.replace("mlx==", "mlx[cuda12]==")
        for x in project["dependencies"] + extras["mlx"] + extras["train"]
        if not x.startswith(("dramatist[", "onnxruntime"))
    ]
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgomp1")
        .pip_install(*deps)
        .env(
            {
                "PYTHONPATH": "/code",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "1",
            }
        )
        .pip_install("nvidia-cuda-nvcc-cu12", "nvidia-cuda-cccl-cu12")
        .pip_install("nvidia-cuda-runtime-cu12")
        .run_commands(
            "python -c \"import sysconfig,pathlib,shutil; p=pathlib.Path(sysconfig.get_paths()['purelib'])/'nvidia'; [shutil.copytree(d,'/opt/cuda/include',dirs_exist_ok=True) for d in p.glob('cuda*/include')]\"",
            "ls /opt/cuda/include/cuda_bf16.h /opt/cuda/include/crt/host_config.h /opt/cuda/include/cuda/std >/dev/null",
        )
        .env({"CUDA_HOME": "/opt/cuda"})
    )


def modal_image(modal, *, interpret_sizes=()):
    """Add training and evaluation dependencies to the inference runtime."""
    extras = tomllib.loads(Path("pyproject.toml").read_text())["project"]["optional-dependencies"]
    image = (
        inference_image(modal)
        # tml-renderers imports torch even for text-only scoring.
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install(*extras["inkling"], "tiktoken==0.14.0")
        .run_commands(
            "python -c 'from tml_renderers import renderers; renderers.Inkling2(effort=0.0)'"
        )
    )
    if interpret_sizes:
        from dramatist.training.reference import model_reference, reference_hashes

        image = image.pip_install(
            *(x for x in extras["interpret"] if not x.startswith("dramatist["))
        ).run_commands("python -c 'from transformer_lens import HookedRootModule'")
        for size in interpret_sizes:
            repo, revision = model_reference(size)
            files = [*reference_hashes(size), "tokenizer.json"]
            image = image.run_commands(
                'HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; '
                f"snapshot_download({repo!r}, revision={revision!r}, allow_patterns={files!r}, "
                f"local_dir='/base/{size}')" + '"'
            )
    image = (
        image.add_local_dir("dramatist", "/code/dramatist", ignore=lambda p: p.suffix != ".py")
        .add_local_file("experiments/zero/__init__.py", "/code/experiments/zero/__init__.py")
        .add_local_file("scripts/modal/reinforce.py", "/code/scripts/modal/reinforce.py")
    )
    for folder in ("configs", "characters/zero-rebuild", "experiments/zero/rl"):
        image = image.add_local_dir(
            folder, "/code/" + folder, ignore=lambda p: p.suffix not in {".json", ".md"}
        )
    return image


def launch(expected, resume_step=0, *, expanded=False):
    import modal

    root = ROOT_380 if expanded else ROOT
    suffix = "-380" if expanded else ""
    if resume_step:
        if len(expected) != 1 or resume_step < 1:
            raise ValueError("Isolated recovery requires one size and a positive step")
        suffix += f"-{next(iter(expected))}-from-{resume_step}"
    receipt = root / f"variant-b-modal{suffix}.json"
    if receipt.exists():
        raise RuntimeError(f"Check the existing call in {receipt} before resubmitting")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    secret = modal.Secret.from_name("dramatist-tinker", required_keys=["TINKER_API_KEY"])
    app = modal.App("dramatist-zero-e3-b" + suffix)
    volume = modal.Volume.from_name("dramatist-sft")
    image = modal_image(modal)
    for size in expected:
        path = root / size / "train.json"
        image = image.add_local_file(path, f"/code/{path}")

    @app.function(
        image=image,
        gpu="L4",
        cpu=(3, 4),
        memory=(16384, 24576),
        timeout=10800,
        max_containers=1,
        retries=0,
        scaledown_window=2,
        volumes={"/outputs": volume},
        serialized=True,
        secrets=[secret],
    )
    def train(plans, from_step):
        import os
        import subprocess
        import sys
        import time

        volume.reload()
        workers = {}
        try:
            for size, pin in plans.items():
                env = dict(
                    os.environ,
                    WANDB_MODE="offline",
                    WANDB_DISABLE_CODE="true",
                    WANDB_NAME=f"zero-{size}-e3-variant-b",
                    OPENBLAS_NUM_THREADS="1",
                )
                workers[size] = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "/code/scripts/modal/reinforce.py",
                        "--worker",
                        size,
                        pin,
                        str(from_step),
                        "380" if expanded else "200",
                    ],
                    env=env,
                    cwd="/code",
                )
            while any(p.poll() is None for p in workers.values()):
                time.sleep(10)
                volume.commit()
        finally:
            for proc in workers.values():
                if proc.poll() is None:
                    proc.terminate()
            volume.commit()
        results = {size: p.returncode for size, p in workers.items()}
        if any(results.values()):
            raise RuntimeError(f"Worker exit codes {results}")
        return results

    with modal.enable_output(), app.run(detach=True):
        call = train.spawn(expected, resume_step)
        info = {
            "app": app.app_id,
            "call": call.object_id,
            "revision": revision,
            "plans": expected,
            "resume_step": resume_step,
            "start": time.time(),
        }
        with receipt.open("x") as f:
            json.dump(info, f, indent=2)
        print(info, flush=True)
        try:
            print(call.get(timeout=180))
        except TimeoutError:
            print("Detached call pending. Check the Modal app logs for progress.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        asyncio.run(worker(*sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--expanded", action="store_true", help="Use the separate 380-prompt study"
        )
        parser.add_argument("--launch", action="store_true", help="Start paid GPU training")
        parser.add_argument("--resume-size", choices=SIZES, help="Recover only this stopped worker")
        parser.add_argument("--from-step", type=int, help="Require this exact saved optimizer step")
        args = parser.parse_args()
        if (args.resume_size is None) != (args.from_step is None) or (
            args.from_step is not None and args.from_step < 1
        ):
            parser.error("Use --resume-size and a positive --from-step together")
        plans = preflight(
            (args.resume_size,) if args.resume_size else SIZES, expanded=args.expanded
        )
        if args.launch:
            launch(plans, args.from_step or 0, expanded=args.expanded)
