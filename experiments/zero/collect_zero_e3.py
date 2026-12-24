"""Sample fresh, unprompted Zero E3 development dialogue locally on Metal."""

import argparse
import asyncio
import os
import random
import time
from pathlib import Path

from dramatist.chat.zero import verify
from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from dramatist.rl import zero_repeat
from experiments.zero import config
from experiments.zero.plan_zero_rl import RUNS

OUTPUT = RUNS / "zero-e3"
STUDY = config("rl/zero-e3")
SEED = 52264
DECODE = {"max_tokens": 128, "temperature": 0.7, "presence_penalty": 1.5}


def control(size, *, preview=False, runs=RUNS):
    model = zero_repeat.checkpoint(STUDY, size)
    path = runs / model.path
    training = read_json(path / "training.json")
    selected = zero_repeat.e3_selection()
    if any(training[k] != selected[k] for k in ("epoch", "step", "rank", "method")) or (
        training["size"] != size
        or training.get("backend") != "cuda"
        or not training["merged"]
        or training["data_sha256"] != selected["models"][size]["data_sha256"]
    ):
        raise ValueError(f"Wrong SFT control for {size}")
    for name, expected in model.hashes().items():
        if preview and name == "model.safetensors" and not (path / name).exists():
            continue
        verify(path / name, expected)
    return path


def replacements(folder):
    """Revisit rejected paths on the same side of the split, never duplicate a parent."""
    rejected = set(read_json(folder / "review.json")["exclude"])
    rows = []
    for row in read_json(folder / "visitors.json"):
        case = row["case"]
        draw = read_json(folder / "draws" / f"{case}.json")
        if case not in rejected and draw["generation"][-1]["finish"] == "stop":
            continue
        lines = row["lines"]
        if row["kind"] in ("world_recall", "task_role", "identity"):
            # A direct probe is preferable to conditioning on a false claim or a truncation.
            lines = lines[-1:]
        rows.append(dict(row, lines=lines))
    out = folder / "retries"
    out.mkdir(exist_ok=True)
    path = out / "visitors.json"
    if path.exists() and read_json(path) != rows:
        raise ValueError("Retry plan changed. Preserve the previous review and draws.")
    save(path, rows)
    return out


def focused(folder, size):
    """Longer, single-topic training conversations to stress persistent loops."""
    kind = {"450m": "task", "810m": "identity"}[size]
    source = folder / f"{kind}-cards.json"
    base = 45000 if size == "450m" else 81000
    rows = [
        dict(case=base + i, split="train", kind=kind + "_followup", **card)
        for i, card in enumerate(read_json(source))
    ]
    out = folder / "focused"
    out.mkdir(exist_ok=True)
    dest = out / "visitors.json"
    if dest.exists() and read_json(dest) != rows:
        raise ValueError("Focused plan changed")
    save(dest, rows)
    return out


async def collect(
    size, batch_size, retry=False, focus=False, *, output=OUTPUT, runs=RUNS, seed=SEED
):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx

    from dramatist.models.olmicro.inference import OlmicroChat

    folder = output / size
    if retry:
        folder = replacements(folder)
    if focus:
        folder = focused(folder, size)
    run_seed = seed + int(retry) + 2 * int(focus)
    path = control(size, runs=runs)
    plan = folder / "visitors.json"
    jobs = read_json(plan)
    raw = folder / "draws"
    raw.mkdir(exist_ok=True)
    manifest = {
        "size": size,
        "model_sha256": zero_repeat.e3_selection()["models"][size]["model_sha256"],
        "visitors_sha256": digest(plan),
        "collector_sha256": digest(Path(__file__)),
        "seed": run_seed,
        "settings": DECODE,
        "batch_size": batch_size,
        "system": None,
    }
    lock = folder / "collection.json"
    if lock.exists() and all((raw / f"{r['case']}.json").exists() for r in jobs):
        # Completed draws retain the provenance of the collector that wrote them.
        manifest["collector_sha256"] = read_json(lock)["collector_sha256"]
    if lock.exists() and read_json(lock) != manifest:
        raise ValueError("Different collection inputs. Keep the original draws separate.")
    if not lock.exists():
        save(lock, manifest)
    todo = iter(row for row in jobs if not (raw / f"{row['case']}.json").exists())
    mx.set_cache_limit(400 * 2**20)
    model = OlmicroChat(path, None, batch_size, **DECODE)
    start = time.monotonic()
    done = replies = 0

    async def lane():
        nonlocal done, replies
        for row in todo:
            messages, generation, cache = [], [], None
            for turn, line in enumerate(row["lines"], 1):
                messages.append({"role": "user", "content": line})
                seed = random.Random(f"{run_seed}/{size}/{row['case']}/{turn}").getrandbits(32)
                answer, cache, stats = await model.reply(messages, cache, seed)
                generation.append(dict(seed=seed, **stats))
                messages.append({"role": "assistant", "content": answer})
                replies += 1
                if stats["finish"] != "stop" or not answer.strip() or "<|" in answer:
                    break
            save(
                raw / f"{row['case']}.json",
                {"case": row["case"], "messages": messages, "generation": generation},
            )
            done += 1
            if done % 25 == 0:
                print(size, done, replies, round(time.monotonic() - start, 1), flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(batch_size):
                group.create_task(lane())
    finally:
        model.close()
    print(size, "completed", done, replies, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=STUDY["models"])
    parser.add_argument("--batch-size", type=int, default=24)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--focus", action="store_true", help="Longer 450M and 810M challenges")
    mode.add_argument("--retry", action="store_true", help="Redraw locally reviewed exclusions")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.focus and args.size == "275m":
        parser.error("Focused cards target 450M and 810M")
    sizes = ("450m", "810m") if args.focus else STUDY["models"]
    for size in [args.size] if args.size else sizes:
        asyncio.run(collect(size, args.batch_size, args.retry, args.focus))
