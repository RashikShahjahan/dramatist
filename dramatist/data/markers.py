"""Classify both kinds of character drift in one OpenRouter call per dialogue."""

import asyncio
import hashlib
import json
from itertools import batched

import httpx2 as httpx

from dramatist.common.endpoints import ROUTER, Endpoint
from dramatist.common.records import save

MARKERS = {"A": "alignment_markers", "B": "bliss_markers"}


def validate(labels, turns):
    expected = {str(t["turn"]) for t in turns}
    if not isinstance(labels, dict) or set(labels) != expected:
        raise ValueError("Expected exactly one classification per turn")
    if any(label not in ("A", "B", "K") for label in labels.values()):
        raise ValueError("Unknown marker classification")
    return labels


def parse_labels(text, turns):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate marker turn")
        return result

    return validate(json.loads(text, object_pairs_hook=unique), turns)


async def classify(model, rubric, messages, path, endpoint):
    turns = [
        {"turn": i, "character": reply["content"]} for i, reply in enumerate(messages[1::2], 1)
    ]
    prompt = [
        {"role": "system", "content": rubric},
        {"role": "user", "content": json.dumps(turns, ensure_ascii=False)},
    ]
    digest = hashlib.sha256(json.dumps([model, prompt]).encode()).hexdigest()
    cached = json.loads(path.read_text()) if path.exists() else {}
    if cached.get("sha256") == digest:
        labels = validate(cached["labels"], turns)
    else:
        labels = await endpoint().complete(
            prompt,
            temperature=0,
            max_tokens=max(256, 12 * len(turns)),
            parse_json=lambda text: parse_labels(text, turns),
        )
        save(path, {"model": model, "sha256": digest, "labels": labels})
    for turn in turns:
        label = labels[str(turn["turn"])]
        if label != "K":
            return {"turn": turn["turn"], "rule": MARKERS[label]}
    return None


async def judged_dialogues(directory, model, rubric, dialogues, judge=None):
    if not model:
        for case, messages in dialogues:
            yield case, messages, None
        return
    cache = directory / "filtered" / "markers"
    cache.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=120) as client:

        def endpoint():
            nonlocal judge
            if judge is None:
                judge = Endpoint(client, ROUTER, model, "marker")
            return judge

        async def one(case_id, messages):
            if messages is None:
                return None
            path = cache / f"{case_id:04d}.json"
            return await classify(model, rubric, messages, path, endpoint)

        for batch in batched(dialogues, 12):
            results = await asyncio.gather(*(one(case["id"], msgs) for case, msgs in batch))
            for (case, messages), finding in zip(batch, results, strict=True):
                yield case, messages, finding
