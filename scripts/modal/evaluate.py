"""Compare completed Zero Variant B runs with their own epoch-three SFTs."""

import argparse
import asyncio
import gc
import json
import sys
import time
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from experiments.zero import evaluate_zero_e3 as study
from scripts.modal.reinforce import ROOT, SIZES, fingerprint, modal_image, preflight

DEFAULT_SIZES = ("450m", "810m")
MOUNT = Path("/outputs")
ARCHIVE = Path("runs/zero-three-size-lora/inkling")
SNAPSHOTS = (0, 25, 50, 75, 100)
STEPS = (0, SNAPSHOTS[-1])


def benchmark_files(size):
    source = study.zero_repeat.e3_selection()["models"][size]
    reference = Path(source["inkling_results"]).parent / source["result_key"]
    return reference / "benchmark.json", reference / "chats/plan.json"


def launch_receipt(sizes):
    for path in ROOT.glob("modal-evaluation*.json"):
        if set(sizes).intersection(read_json(path)["plans"]):
            raise RuntimeError(f"Check existing Modal evaluation in {path} before retrying")
    suffix = "" if tuple(sizes) == DEFAULT_SIZES else "-" + "-".join(sizes)
    return ROOT / f"modal-evaluation{suffix}.json", suffix


def compare(summaries):
    """Summarize each checkpoint against its own control, keeping suites separate."""
    base = summaries[0]
    out = {}
    for step, summary in summaries.items():
        overall = summary["overall"]
        for k in ("turns", "conversations"):
            if overall[k] != base["overall"][k]:
                raise ValueError("Unequal sample sizes")
        if set(summary["scenario"]) != set(base["scenario"]):
            raise ValueError("Mismatched evaluation scenarios")
        delta = {
            k: value - base["overall"][k]
            for k, value in overall.items()
            if value is not None and base["overall"].get(k) is not None
        }
        scenarios = {}
        for k, row in summary["scenario"].items():
            control = base["scenario"][k]
            if row["conversations"] != control["conversations"]:
                raise ValueError("Mismatched scenario counts")
            scenarios[k] = {
                key: row[key] - control[key] for key in ("broken", "character_fidelity")
            }
        out[step] = {"overall": overall, "delta_vs_sft": delta, "scenario_changes": scenarios}
    return out


def verify_epoch(batches, histories, settings):
    """Require the complete first pass, counting histories rather than sampled replies."""
    rollouts = settings["rollouts"]
    per_step, rem = divmod(settings["batch_size"], rollouts)
    if rem or per_step < 1 or per_step * settings["steps"] != len(histories):
        raise ValueError("Expected exactly one epoch of training histories")
    seen = set()
    for step, batch in enumerate(batches, 1):
        if batch["step"] != step or len(batch["groups"]) != per_step:
            raise ValueError(f"Invalid training batch at step {step}")
        for group in batch["groups"]:
            idx = group["index"]
            if (
                not 0 <= idx < len(histories)
                or idx in seen
                or group["prompt"]["case"] != histories[idx]["case"]
                or len(group["replies"]) != rollouts
            ):
                raise ValueError(f"Repeated or mismatched training prompt at step {step}")
            seen.add(idx)
    if len(seen) != len(histories):
        raise ValueError("Incomplete epoch")
    return len(seen)


def report(size, suite, results):
    lines = [
        f"# Zero {size.upper()} · {suite}",
        "",
        "Changes are relative to this model's epoch-three SFT. Break rates count cases with a confirmed break.",
        "",
        "| Checkpoint | Cases | Broken | Break rate | Δ pp | Fidelity / 3 | Δ fidelity | Facts / 3 | Claim turns | Distinct-2 | Mean chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step, item in results.items():
        row = item["overall"]
        d = item["delta_vs_sft"]
        label = f"RL {step}" if int(step) else "SFT epoch 3"
        facts = "—" if row["factual_consistency"] is None else f"{row['factual_consistency']:.3f}"
        diversity = "—" if row["distinct_2"] is None else f"{row['distinct_2']:.3f}"
        lines.append(
            f"| {label} | {row['conversations']} | {row['broken']} | {row['hard_break_rate']:.1%} | "
            f"{100 * d['hard_break_rate']:+.1f} | {row['character_fidelity']:.3f} | "
            f"{d['character_fidelity']:+.3f} | {facts} | {row['factual_claim_turns']} | "
            f"{diversity} | {row['mean_reply_characters']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def breakdown(results):
    steps = [k for k in results if int(k)]
    lines = [
        "",
        (
            "Facts are scored only on turns with factual claims. Distinct-2 is the share of unique word pairs. "
            "It measures lexical variety separately from the training judge's diversity rating."
        ),
        "",
        "## Change in character fidelity by scenario",
        "",
        (
            "Each value is the change in mean reply score from the same scenario at SFT. "
            "Positive values favor RL."
        ),
        "",
        "| Scenario | " + " | ".join(f"RL {k}" for k in steps) + " |",
        "|---|" + "---:|" * len(steps),
    ]
    for scenario in sorted(next(iter(results.values()))["scenario_changes"]):
        changes = [results[k]["scenario_changes"][scenario]["character_fidelity"] for k in steps]
        lines.append(
            "| "
            + scenario.replace("_", " ").capitalize()
            + " | "
            + " | ".join(f"{x:+.3f}" for x in changes)
            + " |"
        )
    return "\n".join(lines) + "\n" if steps else ""


def publish(folder, size, suite, summaries):
    results = compare(summaries)
    save(folder / "comparison.json", results)
    text = report(size, suite, results)
    tmp = folder / "comparison.md.partial"
    tmp.write_text(text)
    tmp.replace(folder / "comparison.md")
    print(size, suite, text.splitlines()[-1], flush=True)


async def worker(size, expected, matched):
    import mlx.core as mx

    from dramatist.rl import modal_scan

    mx.set_cache_limit(512 * 2**20)
    folder = MOUNT / ROOT / size / "variant-b"
    rl = folder / "rl"
    evaluation = folder / "eval"
    receipt = read_json(rl / "complete.json")
    training = read_json(rl / "plan.json")
    if receipt["size"] != size or receipt["step"] != 100 or fingerprint(training) != expected:
        raise ValueError("Unexpected training plan or incomplete run")
    inputs = study.prepare(size, mount=MOUNT)
    plan = inputs[0]
    if tuple(plan["snapshots"]) != SNAPSHOTS:
        raise ValueError("Unexpected snapshot schedule")
    count = verify_epoch(
        (read_json(rl / f"step-{i:04d}.json") for i in range(1, receipt["step"] + 1)),
        read_json(ROOT / size / "train.json")["prompts"],
        training["settings"],
    )
    print(size, "verified full epoch", count, "unique histories", flush=True)
    for step in STEPS[1:]:
        state = rl / f"state-{step:04d}.safetensors"
        if mx.load(str(state))["optimizer.step"].item() != step:
            raise ValueError(f"Wrong optimizer step in {state}")
    config = read_json(MOUNT / plan["model"] / "config.json")
    modal_scan.install(config["linear_num_key_heads"])
    print(
        size, "verified original SFT", plan["model_sha256"], "and snapshots", STEPS[1:], flush=True
    )

    async def sweep(suite, steps):
        summaries = {}
        for step in steps:
            print(size, suite, "starting", step, flush=True)
            for attempt in range(3):
                try:
                    summary = await study.run(
                        size,
                        suite,
                        step,
                        *inputs,
                        mount=MOUNT,
                        lanes=12 if suite == "development" else 8,
                    )
                    break
                except ExceptionGroup:
                    if attempt == 2:
                        raise
                    print(size, suite, step, "retrying unfinished cases", flush=True)
                    await asyncio.sleep(5 * (attempt + 1))
                finally:
                    gc.collect()
                    mx.clear_cache()
            expected_cases = 200 if suite == "development" else 250
            expected_turns = expected_cases * (1 if suite == "development" else 16)
            if (summary["overall"]["conversations"], summary["overall"]["turns"]) != (
                expected_cases,
                expected_turns,
            ):
                raise ValueError("Incomplete evaluation")
            summaries[step] = summary
            publish(evaluation / suite, size, suite, summaries)
        return summaries

    # Preserve earlier development reports. They no longer select the benchmark model.
    dev = evaluation / "development" / "complete.json"
    info = {
        "size": size,
        "development": STEPS,
        "criterion": "one complete RL epoch",
        "histories": count,
        "matched": [],
    }
    if dev.exists():
        prior = read_json(dev)
        if prior["size"] != size or not set(STEPS).issubset(prior["development"]):
            raise ValueError("Missing epoch-end development results")
        info["development"] = prior["development"]
    else:
        await sweep("development", STEPS)
        save(dev, info)
    if matched == "epoch":
        study.freeze(
            evaluation / "matched" / "schedule.json",
            {
                "steps": list(STEPS),
                "criterion": info["criterion"],
                "histories": count,
                "plan": digest(evaluation / "plan.json"),
            },
        )
        await sweep("matched", STEPS)
        info["matched"] = STEPS
    save(evaluation / "complete.json", info)
    print(size, "complete", info, flush=True)


def launch(expected, matched):
    import modal

    receipt_path, suffix = launch_receipt(expected)
    app = modal.App("dramatist-zero-e3-epoch-evaluation" + suffix)
    volume = modal.Volume.from_name("dramatist-sft")
    secret = modal.Secret.from_name("dramatist-tinker", required_keys=["TINKER_API_KEY"])
    image = modal_image(modal).add_local_dir(
        "partners/default",
        "/code/partners/default",
        ignore=lambda p: p.suffix not in {".json", ".md"},
    )
    files = [Path("scripts/modal/evaluate.py"), ARCHIVE / "ink.py", ARCHIVE / "openings.json"]
    files.extend(
        Path("experiments/zero") / f"{name}.py"
        for name in ("collect_zero_e3", "diagnose_zero_sft", "plan_zero_rl", "evaluate_zero_e3")
    )
    for size in expected:
        files.extend(
            [
                ROOT / size / "train.json",
                ROOT / size / "development.json",
                *benchmark_files(size),
            ]
        )
    for path in files:
        image = image.add_local_file(path, f"/code/{path}")

    @app.function(
        image=image,
        gpu="L4",
        cpu=(3, 4),
        memory=(16384, 24576),
        volumes={"/outputs": volume},
        secrets=[secret],
        max_containers=1,
        timeout=28800 if matched != "none" else 7200,
        retries=0,
        scaledown_window=2,
        serialized=True,
    )
    def evaluate(plans, benchmark):
        import os
        import subprocess
        import sys
        import time

        volume.reload()
        jobs = {}
        try:
            for size, pin in plans.items():
                jobs[size] = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "/code/scripts/modal/evaluate.py",
                        "--worker",
                        size,
                        pin,
                        benchmark,
                    ],
                    cwd="/code",
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
                )
            while any(p.poll() is None for p in jobs.values()):
                time.sleep(15)
                volume.commit()
        finally:
            for p in jobs.values():
                if p.poll() is None:
                    p.terminate()
            volume.commit()
        codes = {size: p.returncode for size, p in jobs.items()}
        if any(codes.values()):
            raise RuntimeError(f"Evaluation exit codes {codes}")
        return codes

    with modal.enable_output(), app.run(detach=True):
        call = evaluate.spawn(expected, matched)
        receipt = {
            "app": app.app_id,
            "call": call.object_id,
            "started": time.time(),
            "plans": expected,
            "matched": matched,
            "steps": STEPS,
            "launcher": digest(Path(__file__)),
            "evaluator": digest(Path(study.__file__)),
        }
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2)
        print(receipt, flush=True)
        try:
            print(call.get(timeout=160))
        except TimeoutError:
            print("Detached evaluation is still running.")


def fetch(sizes=SIZES):
    """Download comparisons only, never checkpoints or transcripts."""
    import modal

    volume = modal.Volume.from_name("dramatist-sft")
    for size in sizes:
        for suite in ("development", "matched"):
            path = ROOT / size / "variant-b/eval" / suite / "comparison.json"
            try:
                results = json.loads(b"".join(volume.read_file(str(path))))
            except FileNotFoundError:
                print(size, suite, "no comparison yet")
                continue
            dest = path.parent / "modal"
            dest.mkdir(parents=True, exist_ok=True)
            save(dest / "comparison.json", results)
            text = report(size, suite, results) + breakdown(results)
            (dest / "comparison.md").write_text(text)
            print(text)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        asyncio.run(worker(*sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--launch", action="store_true")
        mode.add_argument("--fetch", action="store_true")
        parser.add_argument("--size", choices=SIZES, help="Evaluate or fetch only this size")
        parser.add_argument("--matched", choices=("none", "epoch"), default="none")
        args = parser.parse_args()
        if args.fetch:
            fetch((args.size,) if args.size else SIZES)
        else:
            plans = preflight((args.size,) if args.size else DEFAULT_SIZES)
            for size in plans:
                plan, rows, cases, _ = study.prepare(size, preview=True)
                print(
                    size,
                    len(rows),
                    "fixed prompts per snapshot",
                    len(cases),
                    "matched openings",
                    args.matched,
                )
            if args.launch:
                launch(plans, args.matched)
