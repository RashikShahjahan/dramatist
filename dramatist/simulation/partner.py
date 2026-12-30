"""Moving Castles §3.1.1. Plan once, then let the dialogue carry the partner."""

import json
import random
from dataclasses import dataclass

from dramatist.common.profiles import PARTNER, read_json

from .personas import evaluation_pool, load_personas


class Profile:
    def __init__(self, folder=PARTNER):
        self.settings = read_json(folder / "partner.json")
        self.attitudes = read_json(folder / "attitudes.json")
        self.goals = read_json(folder / "goals.json")
        self.articulate = (folder / "articulate.md").read_text().rstrip()
        self.system = (folder / "system.md").read_text().rstrip()
        openers = read_json(folder / "openers.json")
        self.start = openers["start"]
        self.bare_start = openers["bare"]


DEFAULT = Profile()


def training_pool(path=None, seed=60704, eval_seed=42, profile=DEFAULT):
    people = load_personas(path)
    # Tiny local fixtures are treated as dedicated training sources.
    if len(people) > 400:
        reserved = set(evaluation_pool(people, eval_seed))
        reserved.update(evaluation_pool(people, eval_seed, development=True))
        people = [p for p in people if p not in reserved]
    return random.Random(seed).sample(people, min(profile.settings["pool_size"], len(people)))


def sample(rng, pool, profile=DEFAULT):
    return {
        "persona_text": rng.choice(pool),
        "attitude": rng.choice(profile.attitudes),
        "goal_seed": rng.choice(profile.goals),
        "bare_opener": rng.random() < profile.settings["bare_probability"],
    }


def goal_messages(spec, profile=DEFAULT):
    fields = {key: spec[key] for key in ("persona_text", "attitude", "goal_seed")}
    return [
        {"role": "system", "content": profile.articulate},
        {"role": "user", "content": json.dumps(fields, ensure_ascii=False)},
    ]


@dataclass(frozen=True)
class Partner:
    system: str
    start: str

    @classmethod
    def from_goal(cls, spec, goal, profile=DEFAULT):
        system = profile.system.format(
            persona_text=spec["persona_text"], attitude=spec["attitude"], goal=goal
        )
        return cls(system, profile.bare_start if spec["bare_opener"] else profile.start)

    def messages(self, history):
        """Keep the private start cue in the prefix, outside the exported dialogue."""
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.start},
        ]
        if len(history) % 2:
            raise ValueError("Expected complete exchanges before the partner speaks")
        for i, message in enumerate(history):
            if message["role"] != ("user", "assistant")[i % 2]:
                raise ValueError("Expected alternating user and assistant messages")
            role = ("assistant", "user")[i % 2]
            messages.append({"role": role, "content": message["content"]})
        return messages


class Persona:
    """Adapt the original two-teacher conversation to the episode loop."""

    def __init__(self, teacher, profile=DEFAULT):
        self.teacher = teacher
        self.profile = profile

    async def initialize(self, case):
        return {"goal": await self.teacher.complete(goal_messages(case, self.profile))}

    async def next_input(self, case, record):
        speaker = Partner.from_goal(case, record["goal"], self.profile)
        return await self.teacher.complete(speaker.messages(record["messages"]))
