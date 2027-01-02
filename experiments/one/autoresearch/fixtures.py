"""Deterministic synthetic One windows. Never read the pilot or a journal."""

import hashlib
import random

import numpy as np

from dramatist.simulation.experience import CONTEXT, RESERVE, Pair, Window, compact
from dramatist.simulation.exploration import Decision


def fixture(codec, seed):
    rng = random.Random(seed)
    words = [
        "map",
        "blue",
        "street",
        "book",
        "river",
        "city",
        "bridge",
        "tea",
        "letter",
        "north",
        "moon",
        "tree",
    ]
    window = Window(codec)
    index = 0
    # Alternate birth and rollover windows, varying both density and padding.
    overlap = 0 if seed % 2 == 0 else 12_000
    while True:
        page = " ".join(rng.choices(words, k=rng.randint(320, 730)))
        state = {
            "page": {"url": f"https://example.invalid/{index}", "text": page},
            "links": [],
            "extra": [],
            "warnings": [],
            "recalled": [],
            "mood": {"valence": 0.3, "arousal": 0.2},
        }
        if not index:
            state["recent"] = []
        text = compact(state)
        prompt = codec.input(text)
        if window.length + len(prompt.ids) + RESERVE > CONTEXT:
            break
        thought = " ".join(rng.choices(words, k=rng.randint(10, 24)))
        answer = codec.answer(Decision(thought=thought))
        pair = Pair(text, prompt, answer, str(index), window.length >= overlap)
        window.pairs.append(pair)
        window.length += len(pair)
        index += 1
    row = window.pack()
    pad = codec.tokenizer.token_to_id("<|pad|>")
    ids = np.array(row["ids"] + [pad] * (CONTEXT - row["length"]), dtype=np.int32)
    positions = np.array(row["positions"], dtype=np.int32)
    if not len(positions) or len(ids) != CONTEXT or positions[-1] >= row["length"] - 1:
        raise ValueError("Malformed research fixture")
    return ids, positions


def signature(row):
    return hashlib.sha256(b"".join(x.tobytes() for x in row)).hexdigest()
