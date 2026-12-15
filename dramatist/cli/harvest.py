"""Harvest RL prompts from a completed, judged development evaluation."""

import argparse
from pathlib import Path

from dramatist.common.records import save
from dramatist.rl.harvest import LIMITS, harvest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New prompts JSON file")
    parser.add_argument("--seed", type=int, default=42)
    for name, limit in LIMITS.items():
        parser.add_argument(f"--{name}", type=int, default=limit, help=f"Cap (default {limit})")
    args = parser.parse_args()
    limits = {name: getattr(args, name) for name in LIMITS}
    if args.output.exists() or min(limits.values()) < 0:
        parser.error("Choose a fresh --output file and nonnegative caps")
    try:
        data = harvest(args.evaluation, args.seed, limits)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, data)
    print(f"Saved {len(data['prompts'])} prompts to {args.output} {data['counts']}")
