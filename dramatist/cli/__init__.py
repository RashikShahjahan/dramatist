"""Dispatch commands without loading MLX for data-only workflows."""

import argparse
import subprocess
import sys
from importlib import import_module

COMMANDS = ("simulate", "generate", "filter", "evaluate", "train", "benchmark", "verify")


def main():
    parser = argparse.ArgumentParser(prog="dramatist", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv[:2] = [f"dramatist {command}"]
    if command == "verify":
        from dramatist.common.profiles import ROOT

        return subprocess.call(
            ["uv", "run", "--python", "3.12", str(ROOT / "verify_olmicro.py"), *sys.argv[1:]]
        )
    return import_module(f"dramatist.cli.{command}").main()
