"""Validate training inputs and freeze the reward settings before sampling."""

import math

from tokenizers import Tokenizer

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import config, hashes, read_json, resolve
from dramatist.common.records import digest, save
from dramatist.rl import zero_group, zero_repeat
from dramatist.rl.harvest import prepare
from dramatist.rl.rewards import reward_plan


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
        reward = zero_repeat.repeat_plan(args, data, prompts, checkpoint, version)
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
