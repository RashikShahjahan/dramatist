"""Probe independent empty-graph starts, stopping before any proposed web action."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import save

from .generate import prepare, propose
from .run import instructions, start


def sample(folder, count, workers):
    folder.mkdir(parents=True, exist_ok=True)
    prompt = prepare(folder, instructions(), web=True)

    def first(index):
        trace = start()
        path = folder / f"first-{index:03d}.json"
        if path.exists():
            return read_json(path)
        decision = propose(trace, prompt, web=True)
        row = {
            "index": index,
            "state": trace.visible(),
            "decision": decision.model_dump(mode="json", exclude_none=True),
        }
        save(path, row)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(first, range(1, count + 1)):
            print(row["index"], row["decision"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1:
        parser.error("Count and workers must be positive")
    sample(args.output, args.count, args.workers)


if __name__ == "__main__":
    main()
