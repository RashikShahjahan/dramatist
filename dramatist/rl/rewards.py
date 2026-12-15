"""Judge each completion independently, with a separate local repetition check."""

import json
from collections import Counter

from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import ROOT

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


def rubric(character):
    return (
        (ROOT / "configs/rl/rubric.md")
        .read_text()
        .format(
            facts=(character / "evaluation/facts.md").read_text().strip(),
            control=(character / "control.md").read_text().strip(),
        )
    )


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


async def score(judge, system, history, candidate):
    dialogue = json.dumps({"history": history, "candidate": candidate}, ensure_ascii=False)
    return await judge.complete(
        [{"role": "system", "content": system}, {"role": "user", "content": dialogue}],
        temperature=0,
        max_tokens=128,
        parse_json=parse_score,
        json_schema=SCHEMA if judge.url == ROUTER else None,
    )
