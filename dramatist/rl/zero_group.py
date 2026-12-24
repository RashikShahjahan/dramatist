"""Variant B compares the four alternatives to a single Zero history."""

import hashlib
import json
import random
import re

from dramatist.common.profiles import ROOT
from dramatist.rl import rewards
from experiments.zero import config

VERSION = "zero-e3-b"
SIZE = 4
EXPANDED = "zero-e3-380"


def study(dataset=None):
    settings = config("rl/zero-e3-b")
    base = config(settings["base"])
    if (
        settings["version"] != VERSION
        or base["version"] != "zero-e3-v1"
        or base["settings"]["rollouts"] != SIZE
        or not 0 <= settings["diversity_weight"] <= 1
    ):
        raise ValueError("Invalid Zero variant B profile")
    if dataset is not None:
        if dataset != EXPANDED:
            raise ValueError("Unknown Variant B training set")
        manifest = config("rl/zero-e3-380")
        base["dataset"] = dataset
        base["settings"]["steps"] = 190
        base["snapshots"] = [0, 50, 100, 150, 190]
        for size, spec in base["models"].items():
            spec["per_split"] = manifest[size]["counts"]
    for spec in base["models"].values():
        del spec["penalties"]
        for axis, text in settings["quality"].items():
            spec["rubrics"][axis] += " " + text
    return dict(base, version=VERSION, diversity_weight=settings["diversity_weight"])


def comparison_spec(study):
    rubric = (ROOT / "experiments/zero/rl/zero-e3-b.md").read_text()
    return {
        "rubric": rubric.format(**rewards.reference(ROOT / "characters" / study["character"])),
        "weight": study["diversity_weight"],
        "rollouts": SIZE,
    }


def validate(scores):
    if (
        type(scores) is not list
        or len(scores) != SIZE
        or any(type(n) is not int or not 0 <= n <= 10 for n in scores)
    ):
        raise ValueError("Expected four integer scores in [0, 10]")
    return scores


def parse_scores(text):
    if not re.fullmatch(r'\s*\{\s*"scores"\s*:\s*\[[\d,\s]+\]\s*\}\s*', text):
        raise ValueError("Expected one scores array")
    return validate(json.loads(text)["scores"])


async def compare(judge, plan, history, candidates, cache, persist):
    """Blind candidate order, cache one comparison, return scores in rollout order."""
    if len(candidates) != SIZE or any(not isinstance(t, str) for t in candidates):
        raise ValueError("Variant B requires four replies per prompt")
    spec = plan["comparison"]
    payload = [plan["reward"]["judge"], spec, history, candidates]
    key = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    order = list(range(SIZE))
    random.Random(key).shuffle(order)
    if "comparison" not in cache:
        if judge is None:
            raise ValueError("Missing group judgment")
        result = await rewards.request(
            judge,
            spec["rubric"],
            {"history": history, "candidates": [candidates[i] for i in order]},
            None,
            parse_scores,
            128,
        )
        cache["comparison"] = {"key": key, "order": order, "scores": validate(result)}
        persist()
    saved = cache["comparison"]
    if saved["key"] != key or saved["order"] != order:
        raise ValueError("Cached comparison differs from the current group or rubric")
    scores = validate(saved["scores"])
    return [scores[order.index(i)] for i in range(SIZE)]
