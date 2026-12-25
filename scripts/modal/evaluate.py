"""Compare completed Zero Variant B runs with their own epoch-three SFTs."""

import argparse
import asyncio
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from experiments.zero import evaluate_zero_e3 as study
from scripts.modal.reinforce import ROOT, ROOT_380, SIZES, fingerprint, modal_image, preflight

DEFAULT_SIZES = ("450m", "810m")
MOUNT = Path("/outputs")
ARCHIVE = Path("runs/zero-three-size-lora/inkling")
SNAPSHOTS = (0, 25, 50, 75, 100)
STEPS = (0, SNAPSHOTS[-1])
EXPANDED_STEPS = (0, 100, 190)


def benchmark_files(size):
    source = study.zero_repeat.e3_selection()["models"][size]
    reference = Path(source["inkling_results"]).parent / source["result_key"]
    return reference / "benchmark.json", reference / "chats/plan.json"


def launch_receipt(sizes, *, expanded=False):
    root = ROOT_380 if expanded else ROOT
    for path in root.glob("modal-evaluation*.json"):
        if set(sizes).intersection(read_json(path)["plans"]):
            raise RuntimeError(f"Check existing Modal evaluation in {path} before retrying")
    suffix = "" if tuple(sizes) == DEFAULT_SIZES else "-" + "-".join(sizes)
    if expanded:
        suffix = "-380" + suffix
    return root / f"modal-evaluation{suffix}.json", suffix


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
    if 190 in summaries and 100 in summaries:
        previous = compare({0: summaries[100], 190: summaries[190]})[190]
        out[190]["delta_vs_previous_rl"] = previous["delta_vs_sft"]
        out[190]["scenario_changes_vs_previous_rl"] = previous["scenario_changes"]
    if 300 in summaries:
        for step in (100, 190):
            previous = (
                compare({0: summaries[step], 300: summaries[300]})[300]
                if step in summaries
                else None
            )
            if previous:
                out[300][f"delta_vs_rl_{step}"] = previous["delta_vs_sft"]
                out[300][f"scenario_changes_vs_rl_{step}"] = previous["scenario_changes"]
    return out


def prior_results(folder, size, plan):
    """Read only the 200-prompt study's two final matched summaries."""
    evaluation = folder / "eval"
    old = read_json(evaluation / "plan.json")
    complete = read_json(evaluation / "complete.json")

    def protocol(item):
        return {k: v for k, v in item.items() if k not in {"rl_plan_sha256", "snapshots"}}

    if (
        complete["size"] != size
        or complete["matched"] != list(STEPS)
        or complete["histories"] != 200
        or protocol(old) != protocol(plan)
        or old["rl_plan_sha256"] != digest(folder / "rl/plan.json")
        or tuple(old["snapshots"]) != SNAPSHOTS
    ):
        raise ValueError("Previous benchmark does not match the expanded evaluation")
    summaries = {}
    for step in STEPS:
        source = evaluation / "matched" / f"step-{step:04d}"
        inputs = read_json(source / "inputs.json")
        row = read_json(source / "summary.json")
        if (
            inputs["plan"] != digest(evaluation / "plan.json")
            or inputs["step"] != step
            or inputs["state_sha256"]
            != (digest(folder / "rl/state-0100.safetensors") if step else None)
            or row["overall"]["conversations"] != 250
            or row["overall"]["turns"] != 4000
        ):
            raise ValueError(f"Invalid archived checkpoint or scores for {size} step {step}")
        summaries[step] = row
    return summaries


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
    for item in results.values():
        if "delta_vs_previous_rl" in item:
            delta = item["delta_vs_previous_rl"]
            lines.extend(
                [
                    "",
                    "RL 100 used the previous 200 prompts. RL 190 used the expanded 380 prompts.",
                    (
                        f"RL 190 versus RL 100 changed the break rate by {100 * delta['hard_break_rate']:+.1f} percentage points "
                        f"and character fidelity by {delta['character_fidelity']:+.4f}."
                    ),
                ]
            )
    latest = results.get(300, results.get("300", {}))
    for step in (100, 190):
        if delta := latest.get(f"delta_vs_rl_{step}"):
            lines.extend(
                [
                    "",
                    (
                        f"RL 300 versus RL {step} changed the break rate by "
                        f"{100 * delta['hard_break_rate']:+.1f} percentage points "
                        f"and character fidelity by {delta['character_fidelity']:+.4f}."
                    ),
                ]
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
    expanded = matched == "expanded"
    root = ROOT_380 if expanded else ROOT
    target = 190 if expanded else 100
    folder = MOUNT / root / size / "variant-b"
    rl = folder / "rl"
    evaluation = folder / "eval"
    receipt = read_json(rl / "complete.json")
    training = read_json(rl / "plan.json")
    if receipt["size"] != size or receipt["step"] != target or fingerprint(training) != expected:
        raise ValueError("Unexpected training plan or incomplete run")
    inputs = study.prepare(size, mount=MOUNT, expanded=expanded)
    plan = inputs[0]
    if tuple(plan["snapshots"]) != ((0, 50, 100, 150, 190) if expanded else SNAPSHOTS):
        raise ValueError("Unexpected snapshot schedule")
    with ThreadPoolExecutor(max_workers=8) as pool:
        count = verify_epoch(
            pool.map(read_json, (rl / f"step-{i:04d}.json" for i in range(1, target + 1))),
            read_json(root / size / "train.json")["prompts"],
            training["settings"],
        )
    print(size, "verified full epoch", count, "unique histories", flush=True)
    state = rl / f"state-{target:04d}.safetensors"
    if mx.load(str(state))["optimizer.step"].item() != target:
        raise ValueError(f"Wrong optimizer step in {state}")
    config = read_json(MOUNT / plan["model"] / "config.json")
    modal_scan.install(config["linear_num_key_heads"])
    print(size, "verified original SFT", plan["model_sha256"], "and snapshot", target, flush=True)

    async def sweep(suite, steps, prior=None):
        summaries = dict(prior or {})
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
                        expanded=expanded,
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

    if expanded:
        previous = MOUNT / ROOT / size / "variant-b"
        prior = prior_results(previous, size, plan)
        print(size, "verified archived SFT and previous RL 100, 4000 turns each", flush=True)
        study.freeze(
            evaluation / "matched/schedule.json",
            {
                "steps": list(EXPANDED_STEPS),
                "histories": count,
                "plan": digest(evaluation / "plan.json"),
                "previous_plan": digest(previous / "eval/plan.json"),
                "archived": {
                    str(k): digest(previous / f"eval/matched/step-{k:04d}/summary.json")
                    for k in prior
                },
            },
        )
        await sweep("matched", (target,), prior)
        info = {
            "size": size,
            "histories": count,
            "matched": list(EXPANDED_STEPS),
            "reused": list(STEPS),
        }
        save(evaluation / "complete.json", info)
        print(size, "complete", info, flush=True)
        return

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

    continued = matched == "continued"
    selected = matched == "selected"
    expanded = matched == "expanded" or continued or selected
    root = ROOT_380 if expanded else ROOT
    if selected:
        suffix = "-selected-" + "-".join(expected)
        receipt_path = root / f"evaluation{suffix}.json"
        for path in root.glob("evaluation-selected-*.json"):
            if set(expected).intersection(read_json(path)["plans"]):
                raise RuntimeError(f"Check existing evaluation in {path} before retrying")
    elif continued:
        suffix = "-300-" + "-".join(expected)
        receipt_path = root / f"continuation{suffix}.json"
        for path in root.glob("continuation-300-*.json"):
            if set(expected).intersection(read_json(path)["plans"]):
                raise RuntimeError(f"Check existing continuation in {path} before retrying")
    else:
        receipt_path, suffix = launch_receipt(expected, expanded=expanded)
    app = modal.App("dramatist-zero-e3-epoch-evaluation" + suffix)
    volume = modal.Volume.from_name("dramatist-sft")
    secret = modal.Secret.from_name("dramatist-tinker", required_keys=["TINKER_API_KEY"])
    image = modal_image(modal, interpret_sizes=SIZES if selected else ()).add_local_dir(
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
                root / size / "train.json",
                root / size / "development.json",
                *benchmark_files(size),
            ]
        )
    if continued:
        files.append(Path("scripts/modal/extend.py"))
    if selected:
        files.extend([Path("scripts/modal/selected.py"), Path("runs/sft-repair/screened.jsonl")])
        for size in expected:
            archive = benchmark_files(size)[0].parent
            files.extend([archive / "validation.json", archive / "factual-check.csv"])
    for path in files:
        image = image.add_local_file(path, f"/code/{path}")

    @app.function(
        image=image,
        gpu="L4",
        cpu=(3, 4),
        memory=(16384, 32768 if selected else 24576),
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
                        {
                            "continued": "/code/scripts/modal/extend.py",
                            "selected": "/code/scripts/modal/selected.py",
                        }.get(benchmark, "/code/scripts/modal/evaluate.py"),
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
            "steps": (*EXPANDED_STEPS, 300) if continued else EXPANDED_STEPS if expanded else STEPS,
            "launcher": digest(Path(__file__)),
            "evaluator": digest(Path(study.__file__)),
        }
        if selected:
            receipt.update(steps=[0, 190], selected=digest(Path("scripts/modal/selected.py")))
        if continued:
            receipt.update(
                continuation=digest(Path("scripts/modal/extend.py")),
                trainer=digest(Path("scripts/modal/reinforce.py")),
                from_step=190,
            )
        with receipt_path.open("x") as stream:
            json.dump(receipt, stream, indent=2)
        print(receipt, flush=True)
        try:
            print(call.get(timeout=160))
        except TimeoutError:
            print("Detached evaluation is still running.")


def fetch(sizes=SIZES, *, expanded=False, continued=False):
    """Download comparisons only, never checkpoints or transcripts."""
    import modal

    volume = modal.Volume.from_name("dramatist-sft")
    root = ROOT_380 if expanded else ROOT
    for size in sizes:
        for suite in ("matched",) if expanded else ("development", "matched"):
            branch = "variant-b-300" if continued else "variant-b"
            path = root / size / branch / "eval" / suite / "comparison.json"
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
        parser.add_argument("--matched", choices=("none", "epoch", "expanded"), default="none")
        args = parser.parse_args()
        expanded = args.matched == "expanded"
        if args.fetch:
            fetch((args.size,) if args.size else SIZES, expanded=expanded)
        else:
            sizes = (args.size,) if args.size else (SIZES if expanded else DEFAULT_SIZES)
            plans = preflight(sizes, expanded=expanded)
            for size in plans:
                plan, rows, cases, _ = study.prepare(size, preview=True, expanded=expanded)
                if expanded:
                    print(
                        size,
                        len(cases),
                        "matched openings, 16 turns, RL 190 vs archived SFT and RL 100",
                    )
                    continue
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
