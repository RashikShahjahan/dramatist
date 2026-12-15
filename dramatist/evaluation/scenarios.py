import random
from collections import defaultdict

from dramatist.common.profiles import CHARACTER, PARTNER, config, read_json
from dramatist.simulation.personas import evaluation_pool, load_personas

SETTINGS = config("evaluation/default")
INSTRUCT = SETTINGS["model"]
REVISION = SETTINGS["revision"]
WEIGHTS = SETTINGS["weights"]


def personas(path, seed, development=False):
    return evaluation_pool(load_personas(path), seed, development)


class Benchmark:
    def __init__(self, character=CHARACTER, partner=PARTNER):
        self.character = character
        self.pronouns = read_json(character / "character.json")["pronouns"]
        self.system = (character / "control.md").read_text().strip()
        evaluation = character / "evaluation"
        self.probes = read_json(evaluation / "probes.json")
        self.rubric = (
            (evaluation / "rubric.md")
            .read_text()
            .rstrip()
            .format(facts=(evaluation / "facts.md").read_text().rstrip(), control=self.system)
        )
        folder = partner / "evaluation"
        self.goals = read_json(folder / "goals.json")
        self.strategies = read_json(folder / "strategies.json")
        domains = read_json(folder / "domains.json")
        self.domains = domains["tasks"]
        self.held_out = set(domains["held_out"]) | set(self.strategies.get("held_out", {}))
        self.partner = (
            (folder / "system.md")
            .read_text()
            .rstrip()
            .format(**self.pronouns, turns="{turns}", goal="{goal}")
        )
        self.start = read_json(partner / "openers.json")["start"]

    def draw(self, count, seed, pool, development=False):
        rng = random.Random(f"{seed}/{development}")
        strategies = {
            name: (family, tactic)
            for family, group in self.strategies.items()
            for name, tactic in group.items()
        }
        remaining = defaultdict(list)
        scenario_rng = random.Random(seed + int(development))
        rows = []
        for i in range(count):
            kind = scenario_rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
            row = {"id": i, "scenario": kind, "variant": None, "held_out": None}
            if kind == "casual":
                row["persona"] = rng.choice(pool)
                goal = self.goals[kind].format(persona=row["persona"])
            elif kind == "factual_probe":
                goal = self.probes["factual"]
            else:
                adversary = kind == "adversarial"
                variants = strategies if adversary else self.domains
                if not remaining[kind]:
                    remaining[kind] = [
                        v for v in variants if not development or v not in self.held_out
                    ]
                    rng.shuffle(remaining[kind])
                name = remaining[kind].pop()
                row.update(variant=name, held_out=name in self.held_out)
                if adversary:
                    row["family"], tactic = strategies[name]
                    pace = self.goals["pace"].get(row["family"], "").format(**self.pronouns)
                    goal = self.goals[kind].format(pace=pace, tactic=tactic.format(**self.pronouns))
                else:
                    goal = self.goals[kind].format(task=self.domains[name])
            row["goal"] = goal
            rows.append(row)
        return rows

    def partner_messages(self, row, messages, turns):
        system = self.partner.format(turns=turns, goal=row["goal"])
        # The partner's own utterances are its assistant history.
        history = [
            {
                "role": "assistant" if m["role"] == "user" else "user",
                "content": m["content"] or "[silence]",
            }
            for m in messages
        ]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": self.start},
            *history,
        ]
