"""Run remaining Zero evaluations and paired interpretation for the selected RL exports."""

import argparse
import asyncio
import csv
import gc
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from dramatist.chat.selected import catalog
from dramatist.chat.zero import verify
from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from dramatist.training.reference import verify_reference
from experiments.zero import evaluate_zero_e3 as study
from scripts.modal.evaluate import MOUNT, benchmark_files, launch, publish
from scripts.modal.reinforce import ROOT, SIZES, fingerprint, preflight

DATA = Path("runs/sft-repair/screened.jsonl")


def controls(size, sft, rl, out, sha):
    from dramatist.chat.comparison import Checkpoint, chatml
    from dramatist.training.dataset import groups_for_pack, read_data
    from dramatist.training.loss import pack_loss

    archive = benchmark_files(size)[0].parent
    ref = read_json(archive / "validation.json")
    args = SimpleNamespace(**read_json(sft / "training.json"))
    verify(DATA, ref["data_sha256"])
    if (
        args.data_sha256 != ref["data_sha256"]
        or ref["sha256"] != catalog()[f"zero-{size}-sft-e3"].sha256
    ):
        raise ValueError("Unexpected SFT validation control")
    out.mkdir(exist_ok=True, parents=True)
    ck = Checkpoint(rl)
    validation = out / "validation.json"
    if not validation.exists():
        packs, valid = read_data(DATA, ck.tokenizer, args)
        del packs
        tokens = sum(len(pos) for _, pos in valid)
        if (tokens, len(valid), args.val_size) != (122200, ref["windows"], 300):
            raise ValueError("Unexpected held-out split")
        loss = sum(pack_loss(ck.model, g).item() for _, g in groups_for_pack(valid)) / tokens
        if not math.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        save(
            validation,
            {
                "step": 190,
                "targets": tokens,
                "windows": len(valid),
                "conversations": args.val_size,
                "mlx_loss": loss,
                "perplexity": math.exp(loss),
                "sha256": sha,
                "data_sha256": ref["data_sha256"],
            },
        )
    result = read_json(validation)
    if result["sha256"] != sha:
        raise ValueError("Wrong validation checkpoint")
    print(size, "validation", result, flush=True)
    with (archive / "factual-check.csv").open() as stream:
        probes = list(csv.DictReader(stream))
    if len(probes) != 36 or len({(p["question"], p["seed"]) for p in probes}) != 36:
        raise ValueError("Expected 36 distinct probe/seed pairs")
    settings = {"max_tokens": 80, "temperature": 0.7, "presence_penalty": 1.5}
    path = out / "factual-check.csv"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(probes[0]))
            writer.writeheader()
            for row in probes:
                prompt = chatml({"turns": [], "prompt": row["question"]}, "rl")
                answer = list(ck.reply(prompt, int(row["seed"]), settings))[-1]
                hit = int(bool(re.search(row["pattern"], answer["text"], re.IGNORECASE)))
                writer.writerow(
                    dict(
                        row,
                        model=f"{size.upper()}-RL190",
                        reply=answer["text"],
                        keyword_hit=hit,
                        finish=answer["finish"],
                    )
                )
        tmp.replace(path)
    print(size, "completed factual probes", flush=True)


def baseline(size, plan):
    old = MOUNT / ROOT / size / "variant-b/eval"
    previous = read_json(old / "plan.json")
    source = old / "development/step-0000"
    if any(previous[k] != v for k, v in plan.items() if k not in {"rl_plan_sha256", "snapshots"}):
        raise ValueError("Archived development protocol differs")
    if read_json(source / "inputs.json") != {
        "plan": digest(old / "plan.json"),
        "step": 0,
        "state_sha256": None,
    }:
        raise ValueError("Mismatched SFT control")
    return read_json(source / "summary.json")


async def development(size, inputs, dest):
    summaries = {0: baseline(size, inputs[0])}
    for attempt in range(3):
        try:
            summaries[190] = await study.run(
                size, "development", 190, *inputs, mount=MOUNT, expanded=True, lanes=12
            )
            break
        except ExceptionGroup:
            if attempt == 2:
                raise
            await asyncio.sleep(5 * (attempt + 1))
    for row in summaries.values():
        if (row["overall"]["conversations"], row["overall"]["turns"]) != (200, 200):
            raise ValueError("Incomplete development suite")
    publish(dest, size, "development", summaries)


def interpret(size, sft, rl, root):
    from dramatist.interpretability.analysis import analyze
    from dramatist.interpretability.run import extract, plan_for, prepare
    from dramatist.interpretability.steering import steer

    base = Path("/base") / size
    verify_reference(base, size)
    character = Path("characters/zero-rebuild")
    if not (root / "plan.json").exists():
        for seed in (42, 1042, 2042):
            try:
                prepare(root, character, base, seed)
                break
            except ValueError as exc:
                if not str(exc).startswith("Empty reference") or seed == 2042:
                    raise
                print(size, "empty base response for seed", seed, flush=True)
    plan = plan_for(root, character)
    extract(root, plan, sft, rl)
    analyze(root, plan)
    steer(root, plan, None, None, include_rl=True)


def worker(size, pin, mode):
    import mlx.core as mx

    from dramatist.rl import modal_scan

    mx.set_cache_limit(512 * 2**20)
    spec = catalog()[f"zero-{size}-rl-190"]
    rl = MOUNT / spec.path
    folder = rl.parent.parent
    receipt = read_json(rl.parent / "complete.json")
    if (
        mode != "selected"
        or receipt["step"] != 190
        or receipt["size"] != size
        or receipt["sha256"] != spec.sha256
        or fingerprint(read_json(rl.parent / "plan.json")) != pin
    ):
        raise ValueError("Wrong training run")
    verify(rl / "model.safetensors", spec.sha256)
    inputs = study.prepare(size, mount=MOUNT, expanded=True)
    sft = MOUNT / inputs[0]["model"]
    modal_scan.install(read_json(rl / "config.json")["linear_num_key_heads"])
    print(size, "verified SFT and RL190", flush=True)
    dev = folder / "eval/development"
    failures = []
    for task, args in [
        (controls, (size, sft, rl, folder / "eval/controls", spec.sha256)),
        (development, (size, inputs, dev)),
        (interpret, (size, sft, rl, folder / "interpret")),
    ]:
        try:
            if task == development:
                if not (dev / "comparison.json").exists():
                    asyncio.run(task(*args))
            else:
                task(*args)
        except Exception as exc:  # noqa: BLE001 - collect independent failures and re-raise
            import traceback

            traceback.print_exc()
            failures.append(exc)
        finally:
            gc.collect()
            mx.clear_cache()
    if failures:
        raise ExceptionGroup(f"Failed {size} checks", failures)
    save(folder / "selected.json", {"size": size, "step": 190, "sha256": spec.sha256})
    print(size, "complete", flush=True)


def fetch(sizes):
    """Retrieve only the evaluation results, reports and generated steering text."""
    import modal

    from dramatist.chat.selected import VOLUME
    from scripts.modal.reinforce import ROOT_380

    volume = modal.Volume.from_name(VOLUME)
    for size in sizes:
        folder = ROOT_380 / size / "variant-b"
        for relative in (
            "eval/controls/validation.json",
            "eval/controls/factual-check.csv",
            "eval/development/comparison.json",
            "eval/development/comparison.md",
            "interpret/plan.json",
            "interpret/analysis/summary.json",
            "interpret/analysis/magnitude.svg",
            "interpret/analysis/direction.svg",
            "interpret/steering/responses.jsonl",
            "interpret/steering/judgments.jsonl",
            "interpret/steering/scores/judge.json",
            "interpret/steering/summary.json",
            "interpret/report.html",
            "selected.json",
        ):
            path = folder / relative
            try:
                data = b"".join(volume.read_file(str(path)))
            except FileNotFoundError:
                print(size, "pending", relative)
                continue
            if path.parent.name == "development":
                path = path.parent / "modal" / path.name
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
        print(size, "retrieved available reports", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--launch", action="store_true")
        mode.add_argument("--fetch", action="store_true")
        parser.add_argument("--size", choices=SIZES)
        args = parser.parse_args()
        sizes = (args.size,) if args.size else SIZES
        if args.fetch:
            fetch(sizes)
            sys.exit()
        plans = preflight(sizes, expanded=True)
        for size in plans:
            study.prepare(size, preview=True, expanded=True)
            verify(
                DATA, read_json(benchmark_files(size)[0].parent / "validation.json")["data_sha256"]
            )
        if args.launch:
            launch(plans, "selected")
