"""Continue expanded Variant B from 190 and then run the matched step-300 benchmark."""

import argparse
import asyncio
import gc
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from dramatist.chat.zero import verify
from dramatist.common.profiles import ROOT as PROJECT
from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from dramatist.rl.planning import setup
from experiments.zero import evaluate_zero_e3 as study
from scripts.modal import evaluate, reinforce
from scripts.modal.evaluate import EXPANDED_STEPS, MOUNT
from scripts.modal.reinforce import ROOT_380, SIZES, fingerprint

START = 190
END = 300
SNAPSHOTS = [225, 250, 275, END]
BRANCH = "variant-b-300"


def branch_plan(parent):
    if parent["settings"]["steps"] != START or parent["reward"]["snapshots"][-1] != START:
        raise ValueError("Expected a full 190-step parent")
    return dict(
        parent,
        settings=dict(parent["settings"], steps=END),
        reward=dict(parent["reward"], snapshots=SNAPSHOTS),
        continuation={
            "from_step": START,
            "parent": fingerprint(parent),
            "schedule": "cosine steps 191 through 300 of 300",
        },
    )


def inputs(size, mount, *, preview=False):
    """Revalidate the unmodified parent plan against its original model and data."""
    folder = mount / ROOT_380 / size / "variant-b"
    parent = read_json(folder / "rl/plan.json")
    control = study.zero_repeat.e3_selection()["models"][size]
    args = SimpleNamespace(
        **parent["settings"],
        model=mount / control["path"],
        prompts=ROOT_380 / size / "train.json",
        output=folder / "rl",
        resume=True,
        plan_only=preview,
        concurrency=8,
        reward_version=study.zero_group.VERSION,
    )
    plan, prompts, tok = setup(args)
    if len(prompts) != 380 or args.batch_size != 8 or args.rollouts != 4:
        raise ValueError("Expected 380 prompts and two groups of four per step")
    args.steps = END
    return args, branch_plan(plan), prompts, tok


def parent_state(folder, size):
    receipt = read_json(folder / "rl/complete.json")
    report = read_json(folder / "eval/complete.json")
    source = read_json(folder / "eval/matched/step-0190/inputs.json")
    if (
        receipt["size"] != size
        or receipt["step"] != START
        or report["size"] != size
        or report["matched"] != list(EXPANDED_STEPS)
        or report["histories"] != 380
        or source["step"] != START
        or source["plan"] != digest(folder / "eval/plan.json")
    ):
        raise ValueError("Unverified step 190 parent")
    state = folder / "rl/state-0190.safetensors"
    verify(state, source["state_sha256"])
    return state, source["state_sha256"]


async def train(size, expected):
    import mlx.core as mx

    args, plan, prompts, tok = inputs(size, MOUNT)
    if fingerprint(plan) != expected:
        raise ValueError("Unexpected continuation plan")
    base = MOUNT / ROOT_380 / size
    parent = base / "variant-b"
    origin, sha = parent_state(parent, size)
    vault = base / BRANCH / "rl"
    scratch = Path("/tmp") / f"continue-{size}"
    if (vault / "plan.json").exists():
        if read_json(vault / "plan.json") != plan:
            raise ValueError("Different continuation already exists")
        if (vault / "complete.json").exists():
            print(size, "already trained, proceeding to evaluation")
            return
        shutil.copytree(vault, scratch, ignore=shutil.ignore_patterns("*.partial"))
    else:
        scratch.mkdir()
        save(scratch / "plan.json", plan)
    latest = scratch / "latest.safetensors"
    if not latest.exists():
        if (scratch / "metrics.jsonl").exists():
            raise ValueError("Missing continuation optimizer state")
        shutil.copyfile(origin, latest)
        verify(latest, sha)
    saved = mx.load(str(latest))
    step = saved["optimizer.step"].item()
    if not START <= step <= END or not any(k.startswith("master.") for k in saved):
        raise ValueError("Missing or incorrect optimizer and adapter state")
    del saved
    if step == START:
        verify(latest, sha)
    if step in SNAPSHOTS:
        snapshot = scratch / f"state-{step:04d}.safetensors"
        if snapshot.exists():
            verify(snapshot, digest(latest))
            snapshot.unlink()
    args.output = scratch
    os.environ.update(
        WANDB_MODE="offline", WANDB_DISABLE_CODE="true", WANDB_NAME=f"zero-{size}-continue-300"
    )
    print(size, "verified optimizer step", step, "parent state", sha, "target", END, flush=True)
    await reinforce.run_training(size, vault, scratch, args, plan, prompts, tok)


def verify_tail(batches, prompts, schedule):
    """Match each new rollout group to the second shuffled pass."""
    seen = set()
    for batch, (step, indices) in zip(batches, schedule, strict=True):
        if batch["step"] != step or [g["index"] for g in batch["groups"]] != indices:
            raise ValueError(f"Unexpected batch at {step}")
        for g in batch["groups"]:
            idx = g["index"]
            if idx in seen or g["prompt"]["case"] != prompts[idx]["case"] or len(g["replies"]) != 4:
                raise ValueError(f"Invalid continuation group at {step}")
            seen.add(idx)
    if len(seen) != 2 * (END - START):
        raise ValueError("Incomplete continuation")
    return len(seen)


async def benchmark(size, expected):
    import mlx.core as mx

    from dramatist.rl import modal_scan, trainer

    mx.set_cache_limit(512 * 2**20)
    base = MOUNT / ROOT_380 / size
    folder = base / BRANCH
    rl = folder / "rl"
    dest = folder / "eval"
    receipt = read_json(rl / "complete.json")
    plan = read_json(rl / "plan.json")
    if receipt["size"] != size or receipt["step"] != END or fingerprint(plan) != expected:
        raise ValueError("Missing completed step 300")
    parent = base / "variant-b"
    if plan != branch_plan(read_json(parent / "rl/plan.json")):
        raise ValueError("Mismatched parent")
    _, sha = parent_state(parent, size)
    config, rows, cases, openings = study.prepare(size, mount=MOUNT, expanded=True)
    prior = evaluate.prior_results(MOUNT / reinforce.ROOT / size / "variant-b", size, config)
    old = parent / "eval/matched/step-0190/summary.json"
    prior[START] = read_json(old)
    evaluate.compare(prior)
    prompts = read_json(ROOT_380 / size / "train.json")["prompts"]
    schedule = trainer.schedule(len(prompts), SimpleNamespace(**plan["settings"]))
    with ThreadPoolExecutor(8) as pool:
        batches = pool.map(
            read_json, (rl / f"step-{i:04d}.json" for i in range(START + 1, END + 1))
        )
        count = verify_tail(batches, prompts, ((i, ids) for i, ids in schedule if i > START))
    state = rl / f"state-{END:04d}.safetensors"
    if mx.load(str(state))["optimizer.step"].item() != END:
        raise ValueError("Wrong optimizer step")
    config = dict(config, rl_plan_sha256=digest(rl / "plan.json"), snapshots=SNAPSHOTS)
    study.freeze(dest / "plan.json", config)
    study.freeze(
        dest / "matched/schedule.json",
        {
            "steps": [*EXPANDED_STEPS, END],
            "parent_state": sha,
            "parent_summary": digest(old),
            "parent_schedule": digest(parent / "eval/matched/schedule.json"),
            "plan": digest(dest / "plan.json"),
            "additional_histories": count,
        },
    )
    modal_scan.install(read_json(MOUNT / config["model"] / "config.json")["linear_num_key_heads"])
    print(size, "verified 110 additional updates, starting 16-turn benchmark", flush=True)
    for attempt in range(3):
        try:
            summary = await study.run(
                size,
                "matched",
                END,
                config,
                rows,
                cases,
                openings,
                mount=MOUNT,
                expanded=True,
                run_folder=folder,
                lanes=8,
            )
            break
        except ExceptionGroup:
            if attempt == 2:
                raise
            print(size, "retrying unfinished benchmark cases", flush=True)
        finally:
            gc.collect()
            mx.clear_cache()
        await asyncio.sleep(5 * (attempt + 1))
    prior[END] = summary
    evaluate.publish(dest / "matched", size, "matched", prior)
    save(
        dest / "complete.json",
        {
            "size": size,
            "matched": list(prior),
            "reused": list(EXPANDED_STEPS),
            "histories": len(prompts),
            "additional_histories": count,
        },
    )
    print(size, "completed evaluation", flush=True)


def preflight(sizes):
    parents = reinforce.preflight(sizes, expanded=True)
    plans = {}
    for size, pin in parents.items():
        _, plan, _, _ = inputs(size, PROJECT, preview=True)
        if plan["continuation"]["parent"] != pin:
            raise ValueError("Parent changed")
        study.prepare(size, preview=True, expanded=True)
        study.freeze(ROOT_380 / size / BRANCH / "rl/plan.json", plan)
        plans[size] = fingerprint(plan)
        print(size, START, "to", END, "then 250 x 16", plans[size])
    return plans


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, size, pin, mode = sys.argv
        if mode == "continued":
            asyncio.run(train(size, pin))
            # Release all training allocations before loading a fresh unconverted SFT.
            os.execv(
                sys.executable, [sys.executable, "-u", __file__, "--worker", size, pin, "benchmark"]
            )
        elif mode == "benchmark":
            asyncio.run(benchmark(size, pin))
        else:
            raise ValueError(mode)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--launch", action="store_true")
        mode.add_argument("--fetch", action="store_true")
        parser.add_argument("--size", choices=SIZES)
        args = parser.parse_args()
        sizes = (args.size,) if args.size else SIZES
        if args.fetch:
            evaluate.fetch(sizes, expanded=True, continued=True)
        else:
            plans = preflight(sizes)
            if args.launch:
                evaluate.launch(plans, "continued")
