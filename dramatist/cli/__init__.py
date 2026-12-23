"""Dispatch commands without loading MLX for data-only workflows."""

import argparse
import subprocess
import sys
from importlib import import_module

COMMANDS = (
    "chat",
    "playground",
    "simulate",
    "generate",
    "filter",
    "evaluate",
    "rescore",
    "interpret",
    "harvest",
    "reinforce",
    "train",
    "benchmark",
    "verify",
)


def main():
    parser = argparse.ArgumentParser(prog="dramatist", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv[:2] = [f"dramatist {command}"]
    if command == "verify":
        from dramatist.common.profiles import ROOT

        return subprocess.call(
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                "3.12",
                "--with",
                "mlx==0.32.5",
                "--with",
                "mlx-lm==0.32.2",
                "--with",
                "torch==2.11.0",
                "--with",
                "transformers==5.15.1",
                "-m",
                "dramatist.cli.verify",
                *sys.argv[1:],
            ],
            cwd=ROOT,
        )
    return import_module(f"dramatist.cli.{command}").main()
