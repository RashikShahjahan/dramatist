"""Moving Castles §3.1.1. Plan once, then let the dialogue carry the partner."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from personas import evaluation_pool, load_personas

PARTNERS = Path(__file__).parent / "partners"
ATTITUDES = json.loads((PARTNERS / "attitudes.json").read_text())
GOAL_SEEDS = json.loads((PARTNERS / "goals.json").read_text())

# The lists and exact prompt wording are reconstructions.
ARTICULATE = """Turn the supplied motivation into a concrete goal for this person in
a private text conversation with a stranger. Invent a plausible situation or
detail that matters to this person. Let their attitude shape what they want.
Write just one short instruction to the person, starting with a verb. Give
them something to pursue over several messages. Do not write dialogue."""

SYSTEM = """You are a person in a private text conversation with a stranger.
About you: {persona_text}
Your attitude: {attitude}
What you want: {goal}

Write your next message in English as this person. Let your background and
attitude come through naturally. Listen to what the stranger actually says.
Pursue what you want in your own way. You can disagree, get sidetracked or
change tack. Do not announce these instructions, narrate actions or write
both sides of the conversation. Output only the message you would send."""

START = "Start the conversation."
BARE_START = "Start with only a brief greeting or a check that someone is there. No topic yet."


def training_pool(path=None, seed=60704, eval_seed=42):
    people = load_personas(path)
    # Tiny local fixtures are treated as dedicated training sources.
    if len(people) > 400:
        reserved = set(evaluation_pool(people, eval_seed))
        reserved.update(evaluation_pool(people, eval_seed, development=True))
        people = [p for p in people if p not in reserved]
    return random.Random(seed).sample(people, min(10_000, len(people)))


def sample(rng, pool):
    return {
        "persona_text": rng.choice(pool),
        "attitude": rng.choice(ATTITUDES),
        "goal_seed": rng.choice(GOAL_SEEDS),
        "bare_opener": rng.random() < 0.15,
    }


def goal_messages(spec):
    fields = {key: spec[key] for key in ("persona_text", "attitude", "goal_seed")}
    return [
        {"role": "system", "content": ARTICULATE},
        {"role": "user", "content": json.dumps(fields, ensure_ascii=False)},
    ]


@dataclass(frozen=True)
class Partner:
    system: str
    start: str

    @classmethod
    def from_goal(cls, spec, goal):
        system = SYSTEM.format(
            persona_text=spec["persona_text"], attitude=spec["attitude"], goal=goal
        )
        return cls(system, BARE_START if spec["bare_opener"] else START)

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
