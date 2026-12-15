"""Filter a generation run. Uncached character replies go to OpenRouter for paid marker checks."""

import argparse
from pathlib import Path

from dramatist.data.filtering import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Generation directory containing plan.json")
    args = parser.parse_args()
    summary = run(args.directory)
    print(
        f"Kept {summary['filtered']['conversations']} of {summary['input']} conversations "
        f"({summary['truncated']} truncated). See {args.directory / 'filtered/review.html'}"
    )
