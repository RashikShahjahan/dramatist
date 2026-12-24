"""Weighted Zero rewards shared by data preparation, calibration and GRPO."""

import hashlib
import json
import math
import re
from collections import Counter

from dramatist.chat.zero import EXPORTS
from dramatist.common.profiles import ROOT, read_json
from dramatist.rl import rewards

VERSION = "zero-repeat-v1"


def make_plan(config, size):
    spec = config["models"][size]
    if config["version"] != VERSION or not config["judge"].endswith(":free"):
        raise ValueError("Expected Zero repeat study with free Tinker judge")
    return {
        "rubrics": rubrics(config, size),
        "reward": {
            "version": VERSION,
            "schema": rewards.SCHEMA,
            "judge": config["judge"],
            "size": size,
            "weights": spec["weights"],
            "penalties": spec["penalties"],
            "snapshots": config["snapshots"],
        },
    }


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
        or sum(spec["per_split"].values()) != 200
        or EXPORTS[spec["export"]].stage != "sft"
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


def aggregate(spec, scores, history, candidate, tokens, bank):
    """The frozen bank contains the first sample per prior history in order."""
    if set(scores) != set(rewards.AXES):
        raise ValueError("Missing or unexpected score")
    for score in scores.values():
        rewards.parse_score(json.dumps({"score": score}))
    base = math.fsum(scores[axis] * spec["weights"][axis] for axis in rewards.AXES) / 10
    if not words(candidate) or sum(x == 0 for x in scores.values()) >= 2:
        base = 0.0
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
    if protected and sum(words(p) == words(candidate) for p in previous) < 2:
        repeat = None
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
