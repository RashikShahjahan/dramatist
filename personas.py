"""Pinned PersonaHub source and evaluation splits."""

import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

PERSONA_REVISION = "b670a38c38b2acc24839c848a98a475db9e0a685"


def load_personas(path):
    if path is None:
        path = Path(
            hf_hub_download(
                "proj-persona/PersonaHub",
                "persona.jsonl",
                repo_type="dataset",
                revision=PERSONA_REVISION,
            )
        )
    with path.open() as f:
        people = [json.loads(line)["persona"].strip() for line in f if line.strip()]
    people = list(dict.fromkeys(p for p in people if p))
    if not people:
        raise ValueError("Empty persona pool")
    return people


def evaluation_pool(people, seed, development=False):
    if len(people) >= 400:
        # Stable disjoint pools across seeds for the two evaluation rounds.
        people = people[int(development) :: 2]
    return random.Random(seed).sample(people, min(200, len(people)))
