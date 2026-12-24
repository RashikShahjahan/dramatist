"""Frozen inputs for the Zero studies and checkpoint comparisons."""

from pathlib import Path

from dramatist.common.profiles import read_json

ROOT = Path(__file__).resolve().parent


def config(name):
    return read_json(ROOT / f"{name}.json")
