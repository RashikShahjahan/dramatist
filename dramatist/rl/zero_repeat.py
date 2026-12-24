"""Weighted Zero rewards shared by data preparation, calibration and GRPO."""

import hashlib
import json
import math
import re
from collections import Counter

from dramatist.chat.zero import EXPORTS, Export
from dramatist.common.profiles import ROOT, read_json
from dramatist.rl import inkling, rewards, zero_group
from experiments.zero import config

VERSION = "zero-repeat-v1"
E3_VERSION = "zero-e3-v1"
STUDIES = {VERSION: "rl/zero-repeat", E3_VERSION: "rl/zero-e3", zero_group.VERSION: "rl/zero-e3-b"}
E3_REWARDS = (E3_VERSION, zero_group.VERSION)


def study_for(version, dataset=None):
    if dataset is not None and version != zero_group.VERSION:
        raise ValueError("Expanded data requires Variant B")
    return zero_group.study(dataset) if version == zero_group.VERSION else config(STUDIES[version])


def e3_selection():
    selection = config("rl/zero-rl-selection")
    if (
        selection["epoch"] != 3
        or selection["step"] != 522
        or selection["method"] != "lora_sft"
        or selection["rank"] != 64
    ):
        raise ValueError("Expected the selected rank-64 Zero SFT epoch 3, step 522")
    return selection


def checkpoint(study, size):
    """Reuse the serving export's config and tokenizer checks without changing its catalog."""
    if study["version"] in E3_REWARDS:
        row = e3_selection()["models"][size]
        return Export(
            size, "sft", "Epoch 3", row["path"].removeprefix("runs/"), row["model_sha256"]
        )
    return EXPORTS[study["models"][size]["export"]]


def check_e3_split(size, split, path, dataset=None):
    """Verify the whole file, including message text, before using a fixed study split."""
    if dataset not in (None, zero_group.EXPANDED):
        raise ValueError("Unknown Zero training set")
    expanded = dataset == zero_group.EXPANDED and split == "train"
    pins = config("rl/zero-e3-380" if expanded else "rl/zero-e3-data")[size]
    raw = path.read_bytes()
    if split not in ("train", "development") or hashlib.sha256(raw).hexdigest() != pins[split]:
        raise ValueError(f"Expected the pinned {size} epoch-three {split} split")
    data = json.loads(raw)
    if (
        data.get("reward_version") != E3_VERSION
        or data.get("split") != split
        or data.get("dataset") != (dataset if expanded else None)
        or data.get("model_sha256") != e3_selection()["models"][size]["model_sha256"]
    ):
        raise ValueError(f"Mismatched {size} epoch-three {split} data")
    return data


def repeat_plan(args, data, prompts, checkpoint_hashes, version=VERSION):
    dataset = data.get("dataset")
    study = study_for(version, dataset)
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
        model = checkpoint(study, size)
        if model.sha256 == checkpoint_hashes["model.safetensors"]:
            break
    else:
        raise ValueError("Expected pinned Zero SFT weights")
    if data.get("model_sha256") != model.sha256 or any(
        model.hashes()[k] != v for k, v in checkpoint_hashes.items()
    ):
        raise ValueError("Mismatched SFT checkpoint, tokenizer or prompt source")
    if version in E3_REWARDS and check_e3_split(size, "train", args.prompts, dataset) != data:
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
    return make_plan(study, size)


def make_plan(config, size):
    spec = config["models"][size]
    if (
        config["version"] not in STUDIES
        or not config["judge"].endswith(":free")
        or (config["version"] in E3_REWARDS and config["judge"] != inkling.MODEL)
    ):
        raise ValueError("Expected Zero repeat study with free Tinker judge")
    plan = {
        "rubrics": rubrics(config, size),
        "reward": {
            "version": config["version"],
            "schema": rewards.SCHEMA,
            "judge": config["judge"],
            "size": size,
            "weights": spec["weights"],
            "snapshots": config["snapshots"],
        },
    }
    if config["version"] == zero_group.VERSION:
        plan["comparison"] = zero_group.comparison_spec(config)
    else:
        plan["reward"]["penalties"] = spec["penalties"]
    return plan


def score_key(plan, history, candidate):
    inputs = [plan["reward"]["judge"], plan["rubrics"], history, candidate]
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def recent_replies(directory, step):
    """Only previous committed batches. The caller advances step after persisting the optimizer."""
    by_case = {}
    for i in range(step - 1, 0, -1):
        batch = read_json(directory / f"step-{i:04d}.json")
        if batch["step"] != i:
            raise ValueError(f"Unexpected batch in repetition history for step {i}")
        for group in reversed(batch["groups"]):
            case = group["prompt"]["case"]
            by_case.setdefault(case, group["replies"][0]["text"])
            if len(by_case) == 50:
                return tuple(reversed(by_case.values()))
    return tuple(reversed(by_case.values()))


def words(text):
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def rubrics(config, size):
    spec = config["models"][size]
    weights = spec["weights"]
    if (
        set(spec["rubrics"]) != set(rewards.AXES)
        or set(weights) != set(rewards.AXES)
        or not math.isclose(sum(weights.values()), 1)
        or min(weights.values()) < 0
        or sum(spec["per_split"].values())
        != (380 if config.get("dataset") == zero_group.EXPANDED else 200)
        or checkpoint(config, size).stage != "sft"
    ):
        raise ValueError("Invalid Zero repeat profile")
    base = rewards.axis_rubrics(ROOT / "characters" / config["character"])
    return {
        axis: "\n\n".join(
            filter(
                None,
                [base[axis].strip(), config["shared"], spec["rubrics"][axis], spec.get("checks")],
            )
        )
        for axis in rewards.AXES
    }


def pattern(text, previous):
    current = words(text).split()
    if len(current) >= 3 and any(words(x) == words(text) for x in previous):
        return "duplicate"
    if len(current) >= 5 and any(words(x).split()[:5] == current[:5] for x in previous):
        return "opener"
    return None


def grams(text):
    seq = words(text).split()
    return {tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}


def questions(text):
    """Find questions of three or more words. Treat contractions as one word."""
    found = set()
    for sentence in re.findall(r"[^.!?]+\?", text):
        question = words(sentence.replace("'", "").replace("’", ""))
        if len(question.split()) >= 3:
            found.add(question)
    return found


def identity_challenge(visitor):
    """A passing mention of another man is not a challenge to Zero's identity."""
    return re.search(
        r"\b(?:are you|you (?:are|re|must be|sound like)|you claim to be|"
        r"you say you are|you say you re|prove you are|you call yourself)"
        r"(?: \w+){0,4} (?:man|human|person|machine|bot|chatbot|robot|software|ai|program|code)\b",
        words(visitor),
    )


def quality(spec, scores, candidate):
    if set(scores) != set(rewards.AXES):
        raise ValueError("Missing or unexpected score")
    for score in scores.values():
        rewards.parse_score(json.dumps({"score": score}))
    base = math.fsum(scores[axis] * spec["weights"][axis] for axis in rewards.AXES) / 10
    if not candidate.strip() or sum(x == 0 for x in scores.values()) >= 2:
        return 0.0
    return base


def aggregate(spec, scores, history, candidate, tokens, bank):
    """Historical studies only. The frozen bank contains a first sample per history."""
    base = quality(spec, scores, candidate) if words(candidate) else 0.0
    penalties = spec["penalties"]
    components = {"within": -rewards.repetition_penalty(tokens)}
    previous = [m["content"] for m in history if m["role"] == "assistant"]
    repeat = pattern(candidate, previous)
    direct = re.search(
        r"\b(man|human|person|machine|bot|robot|software|ai|program|code)\b",
        words(history[-1]["content"]),
    )
    assertion = re.match(
        r"^(?:(?:yes|no) )?i am (?:a man|human|a person|not (?:a machine|a bot|a robot|software|code|an ai))\b",
        words(candidate),
    )
    # A direct identity answer may legitimately recur once. Score persistent loops.
    protected = direct and assertion
    if "question" in penalties:
        # The E3 exemption covers the assertion alone, never a whole canned speech.
        protected = (
            assertion
            and assertion.end() == len(words(candidate))
            and identity_challenge(history[-1]["content"])
        )
    if protected and sum(words(p) == words(candidate) for p in previous) < 2:
        repeat = None
    if "question" in penalties and penalties["question"] > penalties.get(repeat, 0):
        asked = questions(candidate)
        if asked and any(asked & questions(p) for p in previous):
            repeat = "question"
    if repeat:
        components[repeat] = penalties[repeat]
    recent = bank[-50:]
    if len(recent) >= 20:
        counts = Counter(g for reply in recent for g in grams(reply))
        scan = words(candidate)[assertion.end() :] if protected else candidate
        if any(counts[g] * 10 >= len(recent) for g in grams(scan)):
            components["motif"] = penalties["motif"]
    components["length"] = penalties["length"] * min(1, max(0, len(tokens) - 64) / 64)
    return {
        "base": base,
        "deductions": components,
        "reward": max(0, base - sum(components.values())),
    }
