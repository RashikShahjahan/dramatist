"""Generate training histories only. One L4, original exports, no judge or optimizer."""

import argparse
import asyncio
import sys
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import save
from experiments.zero.collect_zero_e3 import SEED, STUDY, collect
from scripts.modal.reinforce import modal_image

DEST = Path("runs/zero-e3-380")


async def worker(size):
    from dramatist.rl import modal_scan, zero_repeat

    runs = Path("/outputs/runs")
    source = zero_repeat.checkpoint(STUDY, size)
    modal_scan.install(read_json(runs / source.path / "config.json")["linear_num_key_heads"])
    await collect(size, 12, runs=runs, output=Path("/tmp/cards"), seed=SEED + 3)


def launch():
    import modal

    receipt = DEST / "collection-modal.json"
    if receipt.exists():
        raise RuntimeError(f"Check the existing call in {receipt}")
    cards = {size: read_json(DEST / size / "visitors.json") for size in STUDY["models"]}
    app = modal.App("dramatist-zero-e3-expand-380")
    volume = modal.Volume.from_name("dramatist-sft")
    image = modal_image(modal)
    for path in (
        "scripts/modal/collect.py",
        "experiments/zero/plan_zero_rl.py",
        "experiments/zero/collect_zero_e3.py",
    ):
        image = image.add_local_file(path, "/code/" + path)

    @app.function(
        image=image,
        gpu="L4",
        cpu=(3, 4),
        memory=(16384, 24576),
        timeout=1800,
        max_containers=1,
        retries=0,
        scaledown_window=2,
        serialized=True,
        volumes={"/outputs": volume},
    )
    def sample(inputs):
        import os
        import subprocess
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        from dramatist.common.profiles import read_json
        from dramatist.common.records import save
        from experiments.zero.plan_zero_rl import signature

        volume.reload()
        work = Path("/tmp/cards")
        workers = {}
        for size, rows in inputs.items():
            directory = work / size
            directory.mkdir(parents=True, exist_ok=True)
            save(directory / "visitors.json", rows)
            workers[size] = subprocess.Popen(
                [sys.executable, "-u", "-m", "scripts.modal.collect", "--worker", size],
                cwd="/code",
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
            )
        result = {}
        for size, p in workers.items():
            if p.wait():
                raise RuntimeError(f"Failed to sample {size}")
            folder = work / size
            result[size] = {str(f.relative_to(work)): read_json(f) for f in folder.rglob("*.json")}

        def visitor_hashes(path):
            chat = read_json(path)["messages"]
            return {signature([m]) for m in chat if m["role"] == "user"}

        held = set()
        paths = list(
            Path("/outputs/runs/zero-e3").glob("*/variant-b/eval/matched/**/conversation-*.json")
        )
        count = len(paths)
        with ThreadPoolExecutor(max_workers=16) as pool:
            for hashes in pool.map(visitor_hashes, paths):
                held.update(hashes)
        return result, {"conversations": count, "hashes": sorted(held)}

    with modal.enable_output(), app.run(detach=True):
        call = sample.spawn(cards)
        save(receipt, {"app": app.app_id, "call": call.object_id})
        print(app.app_id, call.object_id)
        download(call)


def download(call):
    results, held = call.get()
    for size, files in results.items():
        print(size, len(files), "records")
        for name, value in files.items():
            path = DEST / name
            if not path.resolve().is_relative_to((DEST / size).resolve()) or (
                path.exists() and read_json(path) != value
            ):
                raise ValueError(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            save(path, value)
    print("Matched conversations", held["conversations"])
    save(DEST / "matched-deny.json", held)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        asyncio.run(worker(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--launch", action="store_true", help="Run the paid collection on Modal")
        mode.add_argument("--download", action="store_true", help="Retrieve the existing call")
        if parser.parse_args().download:
            import modal

            download(modal.FunctionCall.from_id(read_json(DEST / "collection-modal.json")["call"]))
        else:
            launch()
