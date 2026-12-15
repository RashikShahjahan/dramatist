"""Compare prompting and training with the Moving Castles §7 experiment."""

import argparse
from pathlib import Path

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import config, profile_args, resolve
from dramatist.interpretability.run import extract, plan_for, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    profile_args(common, partner=False)
    common.add_argument(
        "--output", type=Path, help="Run directory (default runs/interpret/CHARACTER)"
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    prep = commands.add_parser("prepare", parents=[common], help="Generate fixed base responses")
    prep.add_argument("--model", type=Path, help="Local Olmicro base checkpoint")
    prep.add_argument("--seed", type=int, default=42)
    ext = commands.add_parser("extract", parents=[common], help="Record response-token activations")
    ext.add_argument("--sft", type=Path, help="Merged SFT checkpoint")
    ext.add_argument("--rl", type=Path, help="Merged SFT+RL checkpoint")
    commands.add_parser("analyze", parents=[common], help="Compare activations and save directions")
    steering = commands.add_parser("steer", parents=[common], help="Run available interventions")
    steering.add_argument(
        "--judge",
        metavar="MODEL",
        nargs="?",
        const=config("evaluation/default")["judge"],
        help="Opt in to external scoring (can incur charges)",
    )
    steering.add_argument("--judge-url", default=ROUTER)
    args = parser.parse_args()
    try:
        character = resolve("characters", args.character)
        root = args.output or Path("runs/interpret") / character.name
        if args.stage == "prepare":
            if not 0 <= args.seed < 2**32 - 300:
                parser.error("Expected a seed between 0 and 4294966995")
            prepare(root, character, args.model, args.seed)
        else:
            plan = plan_for(root, character)
            if args.stage == "extract":
                extract(root, plan, args.sft, args.rl)
            elif args.stage == "analyze":
                from dramatist.interpretability.analysis import analyze

                analyze(root, plan)
            else:
                from dramatist.interpretability.steering import steer

                steer(root, plan, args.judge, args.judge_url)
        print(f"Finished {args.stage} in {root}")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
