"""Character quality ratings and versioned reward aggregation."""

import json
from collections import Counter

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import ROOT, read_json

from . import legacy_v2

# Historical offline audits import these names from this module.
WEIGHTS = legacy_v2.WEIGHTS
FACTORS = legacy_v2.FACTORS
reward_score = legacy_v2.reward_score
validate_rating = legacy_v2.validate_rating
AXES = ("voice", "world_frame", "personality", "engagement")

SCHEMA = {
    "name": "character_reward",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 10}},
        "required": ["score"],
        "additionalProperties": False,
    },
}


def reference(character):
    nodes = read_json(character / "graph.json")["nodes"]
    return {
        "core": (character / "core.md").read_text().strip(),
        "style": (character / "style.md").read_text().strip(),
        "world": "\n".join(f"- {n['label']}. {n['description']}" for n in nodes),
    }


def axis_rubrics(character):
    directory = ROOT / "configs/rl/axes"
    template = (directory / "template.md").read_text()
    notes = reference(character)
    return {
        axis: template.format(
            **notes,
            axis=axis.replace("_", " "),
            criteria=(directory / f"{axis}.md").read_text().strip(),
        )
        for axis in AXES
    }


def rubric(character, version="mc"):
    if version in ("v1", "v2"):
        return (
            (ROOT / "configs/rl" / f"rubric-{version}.md")
            .read_text()
            .format(
                facts=(character / "evaluation/facts.md").read_text().strip(),
                control=(character / "control.md").read_text().strip(),
            )
        )
    if version not in ("mc", "mc-tuned"):
        raise ValueError(f"Unknown reward version: {version}")
    filename = "rubric.md" if version == "mc" else "rubric-mc-tuned.md"
    return (ROOT / "configs/rl" / filename).read_text().format(**reference(character))


def reward_plan(character, version=None):
    zero = character in (ROOT / "characters/zero", ROOT / "characters/zero-rebuild")
    if version is None:
        version = "mc-split" if zero else "v1"
    if version == "v1":
        return {"rubric": rubric(character, "v1")}
    if not zero:
        raise ValueError(f"Reward {version} requires the Zero or zero-rebuild profile")
    if version == "v2":
        return {"rubric": rubric(character, "v2"), "reward": legacy_v2.settings()}
    if version == "mc-split":
        return {
            "rubrics": axis_rubrics(character),
            "reward": {"version": version, "schema": SCHEMA, "aggregation": "mean"},
        }
    return {"rubric": rubric(character, version), "reward": {"version": version, "schema": SCHEMA}}


def parse_score(text):
    data = json.loads(text)
    if (
        not isinstance(data, dict)
        or set(data) != {"score"}
        or type(data["score"]) is not int
        or not 0 <= data["score"] <= 10
    ):
        raise ValueError("Expected one integer score from 0 through 10")
    return data["score"]


def repetition_penalty(tokens):
    grams = Counter(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return -1.0 if max(grams.values(), default=0) > 5 else 0.0


async def request(judge, system, data, schema, parse, max_tokens):
    dialogue = json.dumps(data, ensure_ascii=False)
    return await judge.complete(
        [{"role": "system", "content": system}, {"role": "user", "content": dialogue}],
        temperature=0,
        max_tokens=max_tokens,
        parse_json=parse,
        json_schema=schema if judge.url == ROUTER else None,
    )


async def score(judge, system, history, candidate):
    """Score one reply against its conversation prefix."""
    data = {"history": history, "candidate": candidate}
    return await request(judge, system, data, SCHEMA, parse_score, 128)


async def assess(judge, plan, history, row, persist, *, bank=(), diversity=None):
    """Persist individual axis judgments before applying any local deductions."""
    from . import zero_group, zero_repeat

    version = plan.get("reward", {}).get("version", "v1")
    if version == zero_group.VERSION and (type(diversity) is not int or not 0 <= diversity <= 10):
        raise ValueError("Variant B requires a group score for this reply")
    if version == "v2":
        await legacy_v2.assess(judge, plan, history, row, persist, request)
    elif version == "mc-split" or version in zero_repeat.STUDIES:
        if version in zero_repeat.STUDIES:
            key = zero_repeat.score_key(plan, history, row["text"])
            if row.get("axis_scores") and row.get("score_key") != key:
                raise ValueError("Cached judgments do not match judge, rubric or dialogue")
            row["score_key"] = key
        scores = row.setdefault("axis_scores", {})
        if (
            not isinstance(scores, dict)
            or set(scores) - set(AXES)
            or any(type(v) is not int or not 0 <= v <= 10 for v in scores.values())
        ):
            raise ValueError("Invalid cached axis scores")
        # One in-flight request per rollout preserves the trainer's concurrency limit.
        for axis in AXES:
            if axis not in scores:
                scores[axis] = await score(judge, plan["rubrics"][axis], history, row["text"])
                persist()
        if version == zero_group.VERSION:
            base = zero_repeat.quality(plan["reward"], scores, row["text"])
            weight = plan["comparison"]["weight"]
            final = base * (1 - weight + weight * diversity / 10)
            row.update(
                score=10 * base,
                diversity=diversity,
                reward=final,
                penalty=final - base,
                zero_votes=sum(v == 0 for v in scores.values()),
            )
            return
        if version in zero_repeat.STUDIES:
            result = zero_repeat.aggregate(
                plan["reward"], scores, history, row["text"], row["tokens"], bank
            )
            row.update(
                score=10 * result["base"],
                penalty=result["reward"] - result["base"],
                reward=result["reward"],
                deductions=result["deductions"],
                zero_votes=sum(v == 0 for v in scores.values()),
            )
            return
        row["score"] = sum(scores.values()) / len(AXES)
    elif version in ("mc", "mc-tuned", "v1"):
        if "score" not in row:
            row["score"] = await score(judge, plan["rubric"], history, row["text"])
            persist()
    else:
        raise ValueError(f"Unknown reward version: {version}")

    row["penalty"] = repetition_penalty(row["tokens"])
    row["reward"] = row["score"] / 10 + row["penalty"]
    if version == "v2":
        row["reward"] = max(0.0, row["reward"])
