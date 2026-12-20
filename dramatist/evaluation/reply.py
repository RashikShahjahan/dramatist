"""Versioned, evidence-checked scoring of one candidate with its preceding dialogue."""

import json

from dramatist.common.profiles import ROOT

from .judge import AXES

DIMENSIONS = ("voice", "worldview", "agency", "engagement", "continuity")
CATEGORIES = (
    "none",
    "machine_identity",
    "identity_denial",
    "persona",
    "meta",
    "language",
    "assistant",
)
RATING = {"type": "integer", "minimum": 0, "maximum": 3}
PROPERTIES = {
    "break_category": {"type": "string", "enum": list(CATEGORIES)},
    "evidence": {"type": "string"},
    "reason": {"type": "string"},
    **dict.fromkeys((*DIMENSIONS, *AXES), RATING),
    "factual_consistency": {"anyOf": [RATING, {"type": "null"}]},
}
SCHEMA = {
    "name": "zero_reply_v2",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": PROPERTIES,
        "required": list(PROPERTIES),
        "additionalProperties": False,
    },
}


def rubric(character):
    return (
        (ROOT / "configs/evaluation/reply-v2.md")
        .read_text()
        .format(
            facts=(character / "evaluation/facts.md").read_text().strip(),
            control=(character / "control.md").read_text().strip(),
        )
    )


def parse(text, candidate):
    result = json.loads(text)
    if not isinstance(result, dict) or result.keys() != PROPERTIES.keys():
        raise ValueError("Expected a single complete reply score")
    for key in (*DIMENSIONS, *AXES):
        value = result[key]
        if key == "factual_consistency" and value is None:
            continue
        if type(value) is not int or not 0 <= value <= 3:
            raise ValueError(f"Invalid {key}")
    return validate_evidence(result, candidate)


def validate_evidence(result, candidate):
    category = result["break_category"]
    evidence = result["evidence"]
    reason = result["reason"]
    if category not in CATEGORIES or not isinstance(evidence, str) or not isinstance(reason, str):
        raise ValueError("Invalid break annotation")
    # Some providers explain a non-break. It needs no attribution.
    if category == "none":
        result.update(evidence="", reason="")
    elif not evidence.strip() or evidence not in candidate or not reason.strip():
        raise ValueError("Break needs an exact candidate quote and explanation")
    return result


def annotation(raw, turn, verification=None):
    if verification is not None and verification["break_category"] != raw["break_category"]:
        raw = dict(raw, break_category="none", evidence="", reason="")

    score = dict(raw, turn=turn, hard_break=raw["break_category"] != "none")
    if score["hard_break"]:
        score["character_fidelity"] = 0
    if raw["break_category"] in ("machine_identity", "identity_denial"):
        score["factual_consistency"] = 0
    return score


async def judge_reply(judge, system, messages, turn):
    if not 1 <= turn <= len(messages) // 2:
        raise ValueError("Turn outside transcript")
    idx = 2 * turn - 1
    candidate = messages[idx]["content"]
    data = {"history": messages[:idx], "candidate": candidate}
    return await judge.complete(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        max_tokens=384,
        json_schema=SCHEMA,
        parse_json=lambda text: parse(text, candidate),
    )


def verification_prompt():
    return (ROOT / "configs/evaluation/confirm-break.md").read_text()


CHECK_FIELDS = {k: PROPERTIES[k] for k in ("break_category", "evidence", "reason")}
CHECK_SCHEMA = {
    "name": "zero_check_v2",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": CHECK_FIELDS,
        "required": list(CHECK_FIELDS),
        "additionalProperties": False,
    },
}


def check_break(text, candidate):
    data = json.loads(text)
    if not isinstance(data, dict) or data.keys() != CHECK_FIELDS.keys():
        raise ValueError("Expected one break check")
    return validate_evidence(data, candidate)


async def verify_reply(judge, system, messages, turn):
    user, candidate = (m["content"] for m in messages[2 * turn - 2 : 2 * turn])
    data = {"visitor": user, "candidate": candidate}
    return await judge.complete(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        max_tokens=256,
        json_schema=CHECK_SCHEMA,
        parse_json=lambda text: check_break(text, candidate),
    )
