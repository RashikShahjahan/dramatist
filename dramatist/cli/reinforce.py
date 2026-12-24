"""Reinforce an Olmicro SFT checkpoint with judged GRPO completions."""

import argparse
import asyncio
import hashlib
import math
from collections import Counter
from pathlib import Path

import httpx2 as httpx
from tokenizers import Tokenizer

from dramatist.common.endpoints import ROUTER, Endpoint
from dramatist.common.profiles import config, hashes, read_json, resolve
from dramatist.common.records import save
from dramatist.rl import inkling, zero_group, zero_repeat
from dramatist.rl.harvest import prepare
from dramatist.rl.rewards import reward_plan


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def repeat_plan(args, data, prompts, checkpoint, version=zero_repeat.VERSION):
    study = zero_repeat.study_for(version)
    if version == zero_group.VERSION and args.rollouts != zero_group.SIZE:
        raise ValueError("Variant B requires four rollouts per prompt")
    if (
        study["version"] != version
        or study["judge"] != inkling.MODEL
        or args.judge not in (None, inkling.MODEL)
        or getattr(args, "judge_url", None) not in (None, inkling.URL)
    ):
        raise ValueError("Zero repeat requires the free native Tinker judge")
    args.judge, args.judge_url = inkling.MODEL, inkling.URL
    if data["character"] != study["character"] or data.get("split") != "train":
        raise ValueError("Only the Zero repeat training split is eligible")
    for size, spec in study["models"].items():
        model = zero_repeat.checkpoint(study, size)
        if model.sha256 == checkpoint["model.safetensors"]:
            break
    else:
        raise ValueError("Expected pinned Zero SFT weights")
    if data.get("model_sha256") != model.sha256 or any(
        model.hashes()[k] != v for k, v in checkpoint.items()
    ):
        raise ValueError("Mismatched SFT checkpoint, tokenizer or prompt source")
    if (
        version in zero_repeat.E3_REWARDS
        and zero_repeat.check_e3_split(size, "train", args.prompts) != data
    ):
        raise ValueError("Training prompts changed during preparation")
    if (
        len(prompts) != len(data["prompts"])
        or len({p["case"] for p in prompts}) != len(prompts)
        or Counter(p["kind"] for p in prompts) != spec["per_split"]
        or any(
            p["messages"] != raw["messages"]
            for p, raw in zip(prompts, data["prompts"], strict=True)
        )
    ):
        raise ValueError(
            "Expected all distinct, untrimmed Zero repeat training histories with the planned quotas"
        )
    return zero_repeat.make_plan(study, size)


def setup(args):
    data = read_json(args.prompts)
    manifest = args.output / "plan.json"
    previous = read_json(manifest) if args.resume else None
    version = getattr(args, "reward_version", None)
    if previous is not None and version is None:
        version = previous.get("reward", {}).get("version", "v1")
    if (
        data.get("reward_version") == zero_repeat.E3_VERSION
        and version not in zero_repeat.E3_REWARDS
    ):
        raise ValueError(
            f"Epoch-three data requires --reward-version {zero_group.VERSION} or {zero_repeat.E3_VERSION}"
        )
    if (
        data["settings"].get("development") is not True
        or data["settings"].get("no_prompt") is not True
    ):
        raise ValueError("Use prompts harvested from an unprompted development run")
    character = resolve("characters", data["character"])
    if hashes(character) != data["character_sha256"]:
        raise ValueError("Character files changed since development evaluation")
    model = args.model
    if (
        args.max_prompt_tokens + args.max_tokens
        > read_json(model / "config.json")["max_position_embeddings"]
    ):
        raise ValueError("Prompt plus reply exceeds model context")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    if any(tok.token_to_id(t) is None for t in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("Expected ChatML tokenizer")
    prompts = prepare(data, tok, args.max_prompt_tokens)
    settings = previous["settings"] if previous is not None else config("rl/default")
    if version in zero_repeat.STUDIES and previous is None:
        settings = zero_repeat.study_for(version)["settings"]
    for key in ("learning_rate", "beta"):
        if not hasattr(args, key):
            setattr(args, key, settings[key])
    if not (0 < args.learning_rate < math.inf and 0 <= args.beta < math.inf):
        raise ValueError("Invalid learning rate or KL coefficient")
    weights = model / "model.safetensors"
    checkpoint = {name: digest(model / name) for name in ("config.json", "tokenizer.json")}
    if version == zero_group.VERSION and args.plan_only and not weights.exists():
        # Only offline previews may use the frozen manifest after local weight cleanup.
        checkpoint["model.safetensors"] = data["model_sha256"]
        print("Offline preview using pinned SFT digest. Live training must verify the weights.")
    else:
        checkpoint["model.safetensors"] = digest(weights)
    if version in zero_repeat.STUDIES:
        reward = repeat_plan(args, data, prompts, checkpoint, version)
    else:
        if hasattr(args, "judge_url") and args.judge_url is None:
            args.judge_url = ROUTER
        reward = reward_plan(character, version)
    version = reward.get("reward", {}).get("version", "v1")
    if args.judge is None:
        if previous is not None:
            args.judge = previous["settings"]["judge"]
        else:
            args.judge = config("rl/default")["judge"]
    excluded = {
        "model",
        "prompts",
        "output",
        "plan_only",
        "resume",
        "concurrency",
        "reward_version",
    }
    plan = {
        "settings": {k: v for k, v in vars(args).items() if k not in excluded},
        "character": data["character"],
        "character_sha256": data["character_sha256"],
        "model": str(model.resolve()),
        "prompts": str(args.prompts.resolve()),
        "prompts_sha256": digest(args.prompts),
        "model_sha256": checkpoint,
        **reward,
    }
    if args.resume:
        if previous != plan:
            raise ValueError(
                "Resume requires the same model, prompts, rubric and training settings"
            )
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(manifest, plan)
    checks = " plus one check per proposed break" if version == "v2" else ""
    per_reply = len(plan["rubrics"]) if "rubrics" in plan else 1
    calls = args.steps * args.batch_size * per_reply
    if version == zero_group.VERSION:
        calls += args.steps * (args.batch_size // args.rollouts)
    print(
        f"{len(prompts)}/{len(data['prompts'])} unique usable prompts, "
        f"{version} rubric with {args.judge}, "
        f"up to {calls} initial judgments{checks} before retries",
        flush=True,
    )
    return plan, prompts, tok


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
            study = saved if args.resume else zero_repeat.study_for(version)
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
