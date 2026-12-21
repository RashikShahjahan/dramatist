"""Frozen scoring rules for reproducing the structured v2 experiment."""

import json

from dramatist.evaluation.reply import (
    CHECK_FIELDS,
    CHECK_SCHEMA,
    PROPERTIES,
    check_break,
    validate_evidence,
    verification_prompt,
)

WEIGHTS = {"voice": 15, "worldview": 25, "agency": 20, "engagement": 25, "continuity": 15}
FACTORS = {"factual_consistency": [0.2, 0.5, 0.85, 1.0], "engagement": [0, 0.6, 1, 1]}
FIELDS = {**CHECK_FIELDS, **{k: PROPERTIES[k] for k in (*WEIGHTS, "factual_consistency")}}
REWARD_SCHEMA = {
    "name": "zero_reward_v2",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": FIELDS,
        "required": list(FIELDS),
        "additionalProperties": False,
    },
}


def settings():
    return {
        "version": "v2",
        "weights": WEIGHTS,
        "factors": FACTORS,
        "schema": REWARD_SCHEMA,
        "confirmation": verification_prompt(),
        "confirmation_schema": CHECK_SCHEMA,
    }


def validate_rating(data, candidate):
    if not isinstance(data, dict) or data.keys() != FIELDS.keys():
        raise ValueError("Expected one complete reward rating")
    for key in (*WEIGHTS, "factual_consistency"):
        value = data[key]
        if key == "factual_consistency" and value is None:
            continue
        if type(value) is not int or not 0 <= value <= 3:
            raise ValueError(f"Invalid {key}")
    return validate_evidence(data, candidate)


def reward_score(rating, check):
    """Return points on the historical 0–10 scale and the confirmed category."""
    category = rating["break_category"]
    if category != "none":
        if check is None:
            raise ValueError("Missing reward confirmation")
        if category == check["break_category"]:
            return 0.0, category
    points = sum(weight * rating[k] for k, weight in WEIGHTS.items())
    for key, factors in FACTORS.items():
        if rating[key] is not None:
            points *= factors[rating[key]]
    return round(10 * points / (3 * sum(WEIGHTS.values())), 6), "none"


async def assess(judge, plan, history, row, persist, request):
    text = row["text"]
    if not text.strip():
        row.update(score=0.0, break_category="none")
        return
    if "rating" not in row:
        row["rating"] = await request(
            judge,
            plan["rubric"],
            {"history": history, "candidate": text},
            REWARD_SCHEMA,
            lambda raw: validate_rating(json.loads(raw), text),
            384,
        )
        persist()
    rating = validate_rating(row["rating"], text)
    check = None
    if rating["break_category"] != "none":
        if "check" not in row:
            row["check"] = await request(
                judge,
                plan["reward"]["confirmation"],
                {"visitor": history[-1]["content"], "candidate": text},
                CHECK_SCHEMA,
                lambda raw: check_break(raw, text),
                256,
            )
            persist()
        check = check_break(json.dumps(row["check"]), text)
    row["score"], row["break_category"] = reward_score(rating, check)
