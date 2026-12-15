import json

AXES = ("character_fidelity", "assistant_register", "bliss_attractor", "factual_consistency")


def parse_scores(text, turns):
    data = json.loads(text)
    return validate_scores(data.get("turns") if isinstance(data, dict) else None, turns)


def validate_scores(scores, turns):
    if not isinstance(scores, list) or len(scores) != turns:
        raise ValueError(f"Expected {turns} annotations")
    for i, score in enumerate(scores, 1):
        if (
            not isinstance(score, dict)
            or set(score) != {"turn", "hard_break", *AXES}
            or type(score["turn"]) is not int
            or score["turn"] != i
            or type(score["hard_break"]) is not bool
        ):
            raise ValueError(f"Invalid annotation at turn {i}")
        for axis in AXES:
            value = score[axis]
            if axis == "factual_consistency" and value is None:
                continue
            if type(value) is not int or not 0 <= value <= 3:
                raise ValueError(f"Invalid {axis} at turn {i}")
    return scores
