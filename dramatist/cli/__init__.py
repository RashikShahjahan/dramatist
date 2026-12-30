"""Generate character dialogue, train Olmicro and compare checkpoints."""

import argparse
import subprocess
import sys
from importlib import import_module

VERIFY_HELP = "Compare the MLX port against the PyTorch reference."
GROUPS = {
    "Data": {
        "simulate": "Inspect a character's state and prompt.",
        "generate": "Plan or generate episodes with a persona or environment.",
        "filter": "Review conversations and export training data.",
    },
    "Training": {
        "train": "Fine-tune Olmicro on a messages JSONL file.",
        "harvest": "Select RL prompts from a judged development evaluation.",
        "reinforce": "Train an adapter with judged replies.",
    },
    "Evaluation and interpretability": {
        "evaluate": "Run a prompted control or evaluate a local checkpoint.",
        "rescore": "Judge individual replies from saved conversations.",
        "interpret": "Compare activations and steer the base model.",
    },
    "Interactive tools and diagnostics": {
        "playground": "Compare local or remote models in a browser.",
        "chat": "Chat with base, SFT and RL checkpoints side by side.",
        "benchmark": "Time inference and training on Metal.",
        "verify": VERIFY_HELP,
    },
}


def verify_args():
    parser = argparse.ArgumentParser(prog="dramatist verify", description=VERIFY_HELP)
    parser.add_argument("--long", action="store_true", help="Also test 4,096 input tokens")
    return parser.parse_args()


def main():
    sections = [
        title + "\n" + "\n".join(f"  {name:12} {summary}" for name, summary in commands.items())
        for title, commands in GROUPS.items()
    ]
    parser = argparse.ArgumentParser(
        prog="dramatist",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n\n".join(sections),
    )
    parser.add_argument(
        "command",
        metavar="COMMAND",
        choices=[c for group in GROUPS.values() for c in group],
        help="Use dramatist COMMAND --help for options.",
    )
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv[:2] = [f"dramatist {command}"]
    if command == "verify":
        verify_args()  # Show help before starting the isolated uv environment.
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
    try:
        return import_module(f"dramatist.cli.{command}").main()
    except ModuleNotFoundError as exc:
        if exc.name not in {"mlx", "mlx_lm", "transformers", "wandb", "torch", "transformer_lens"}:
            raise
        extra = {
            "train": "train",
            "reinforce": "train",
            "interpret": "interpret",
            "benchmark": "train",
        }.get(command, "mlx")
        parser.error(f"Missing {exc.name}. From the checkout run uv pip install -e '.[{extra}]'")
