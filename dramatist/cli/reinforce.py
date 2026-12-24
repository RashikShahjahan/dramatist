"""Reinforce an Olmicro SFT checkpoint with judged GRPO completions."""

import argparse
import asyncio
import math
from pathlib import Path

import httpx2 as httpx

from dramatist.common.endpoints import Endpoint
from dramatist.common.profiles import config, read_json
from dramatist.rl import inkling, zero_repeat
from dramatist.rl.planning import setup


async def run(args, plan, prompts, tokenizer):
    from dramatist.rl.trainer import train

    if plan.get("reward", {}).get("version") in zero_repeat.STUDIES:
        judge = await inkling.InklingJudge(args.output / "usage.jsonl", args.concurrency).connect()
        return await train(args, prompts, tokenizer, judge, plan)
    async with httpx.AsyncClient(timeout=180) as client:
        judge = Endpoint(client, args.judge_url, args.judge, "judge")
        await train(args, prompts, tokenizer, judge, plan)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", required=True, type=Path, help="SFT checkpoint")
    parser.add_argument("--prompts", required=True, type=Path, help="JSON from dramatist harvest")
    parser.add_argument("--output", type=Path, required=True, help="New RL run directory")
    parser.add_argument("--judge-url", help="HTTP judge endpoint for standard rewards")
    parser.add_argument(
        "--reward-version",
        choices=("mc", "mc-tuned", "mc-split", "v1", "v2", *zero_repeat.STUDIES),
        help="Zero defaults to mc-split (four calls per reply). Use mc for one call. "
        "Other profiles use v1. zero-e3-b (group comparison), zero-e3-v1 and zero-repeat-v1 (older controls) "
        "use study settings and free Inkling via Tinker. Resume follows the saved plan.",
    )
    parser.add_argument("--concurrency", type=int, default=8, help="Parallel judge requests")
    parser.add_argument("--plan-only", action="store_true", help="Validate and save plan offline")
    parser.add_argument("--resume", action="store_true", help="Continue matching run or plan")
    defaults = config("rl/default")
    default_judge = defaults.pop("judge")
    parser.add_argument("--judge", help=f"Override the judge. New runs use {default_judge}.")
    for key, label in (("learning_rate", "Peak learning rate"), ("beta", "KL coefficient")):
        default = defaults.pop(key)
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=float,
            default=argparse.SUPPRESS,
            help=f"{label}. Standard runs use {default:g}. Resume uses the saved value.",
        )
    for key, value in defaults.items():
        parser.add_argument(
            "--" + key.replace("_", "-"),
            default=argparse.SUPPRESS,
            type=type(value),
            help={
                "batch_size": "Completions per optimizer update",
                "rollouts": "Replies per prompt",
            }.get(key, key.replace("_", " ")),
        )
    args = parser.parse_args()
    try:
        saved = read_json(args.output / "plan.json") if args.resume else {}
        version = args.reward_version or saved.get("reward", {}).get("version")
        if version in zero_repeat.STUDIES:
            study = (
                saved
                if args.resume
                else zero_repeat.study_for(version, read_json(args.prompts).get("dataset"))
            )
            defaults = {key: study["settings"][key] for key in defaults}
        for key, value in defaults.items():
            if not hasattr(args, key):
                setattr(args, key, value)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if (
        min(
            args.steps,
            args.batch_size,
            args.rank,
            args.alpha,
            args.concurrency,
            args.max_tokens,
            args.max_prompt_tokens,
        )
        < 1
        or args.rollouts < 2
        or args.batch_size % args.rollouts
    ):
        parser.error("Use positive sizes and a batch size divisible by at least two rollouts")
    if not (0 <= args.dropout < 1 and 0 <= args.clip_low < 1 and 0 <= args.clip_high < math.inf):
        parser.error("Invalid clipping or dropout settings")
    try:
        plan, prompts, tokenizer = setup(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if not args.plan_only:
        asyncio.run(run(args, plan, prompts, tokenizer))
