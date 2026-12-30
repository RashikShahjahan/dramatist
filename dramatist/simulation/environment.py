"""Observation-driven Partner. Each episode owns its own JSON state."""

import json
import random
from copy import deepcopy

from .extensions import entrypoint


def cases(args, folder, settings, models):
    if args.personas or args.partner:
        raise ValueError("--personas and --partner apply only to persona Partners")
    if not entrypoint(folder, "environment"):
        raise ValueError(f"Missing environment.py or environment package in {folder}")
    scenarios = settings.get("scenarios")
    limit = settings.get("max_turns")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Environment partner.json needs a nonempty scenarios array")
    if type(limit) is not int or limit < 1:
        raise ValueError("Environment max_turns must be a positive integer")
    result = []
    for index in range(args.conversations):
        rng = random.Random(f"{args.seed}/{index}")
        teacher = rng.choices(list(models), weights=list(models.values()))[0]
        result.append(
            {
                "id": index,
                "partner_type": "environment",
                "character_model": args.character_model or teacher,
                "character_seed": rng.getrandbits(64),
                "environment_seed": rng.getrandbits(64),
                "scenario": rng.choice(scenarios),
                "exchanges": limit,
            }
        )
    return result


class Environment:
    def __init__(self, observe):
        self.observe = observe

    async def initialize(self, case):
        return {"partner_state": {}, "done": False}

    async def next_input(self, case, record):
        history = record["messages"]
        # Deliver even the last action. A retry gets the same seed, state and action.
        observation = await self.observe(
            scenario=deepcopy(case["scenario"]),
            seed=case["environment_seed"],
            state=record["partner_state"],
            action=history[-1]["content"] if history else None,
        )
        if observation is None or len(history) == 2 * case["exchanges"]:
            if not history:
                raise ValueError("Environment ended before its first observation")
            record["done"] = True
            return None
        if isinstance(observation, str):
            return observation
        return json.dumps(observation, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
