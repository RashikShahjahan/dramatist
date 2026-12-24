"""Sample fresh, unprompted Zero E3 development dialogue locally on Metal."""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

from dramatist.chat.zero import verify
from dramatist.common.profiles import config, read_json
from dramatist.common.records import save
from dramatist.rl import zero_repeat
from scripts.plan_zero_rl import RUNS, sha

OUTPUT = RUNS / "zero-e3"
STUDY = config("rl/zero-e3")
SEED = 52264
DECODE = {"max_tokens": 128, "temperature": 0.7, "presence_penalty": 1.5}


def control(size):
    model = zero_repeat.checkpoint(STUDY, size)
    path = RUNS / model.path
    training = read_json(path / "training.json")
    selected = zero_repeat.e3_selection()
    if any(training[k] != selected[k] for k in ("epoch", "step", "rank", "method")) or (
        training["size"] != size
        or not training["merged"]
        or training["data_sha256"] != selected["models"][size]["data_sha256"]
    ):
        raise ValueError(f"Wrong SFT control for {size}")
    for name, digest in model.hashes().items():
        verify(path / name, digest)
    return path


async def collect(size, batch_size):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from dramatist.models.olmicro.inference import OlmicroChat

    folder = OUTPUT / size
    path = control(size)
    plan = folder / "visitors.json"
    jobs = read_json(plan)
    raw = folder / "draws"
    raw.mkdir(exist_ok=True)
    manifest = {
        "size": size,
        "model_sha256": zero_repeat.e3_selection()["models"][size]["model_sha256"],
        "visitors_sha256": sha(plan),
        "collector_sha256": sha(Path(__file__)),
        "seed": SEED,
        "settings": DECODE,
        "batch_size": batch_size,
        "system": None,
    }
    lock = folder / "collection.json"
    if lock.exists() and read_json(lock) != manifest:
        raise ValueError("Different collection inputs. Keep the original draws separate.")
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
                seed = random.Random(f"{SEED}/{size}/{row['case']}/{turn}").getrandbits(32)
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
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    for size in [args.size] if args.size else STUDY["models"]:
        asyncio.run(collect(size, args.batch_size))
