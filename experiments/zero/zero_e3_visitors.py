"""Design development-only stress tests. Only visitor wording can come from prior runs."""

import random
import re
from collections import Counter

from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import save
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl.zero_repeat import words
from experiments.zero.collect_zero_e3 import OUTPUT, SEED, STUDY
from experiments.zero.plan_zero_rl import RAW, RUNS, exclusions, keys, signature

CARDS = RUNS / "zero-810m-epoch2-custom400"
SPLITS = ("train", "development")
# In order of the named topics, counts are per split. Deliberately weight missed probes.
TOPICS = [
    "decision",
    "choice",
    "turtle",
    "people",
    "flowers",
    "photos",
    "author",
    "clown",
    "scar",
    "sign",
    "poem",
    "space",
]
FACTS = {
    "275m": (3, 2, 6, 3, 2, 3, 7, 7, 4, 2, 3, 2),
    "450m": (5, 3, 1, 7, 4, 3, 1, 2, 7, 2, 1, 2),
    "810m": (7, 7, 7, 6, 4, 4, 2, 2, 2, 3, 2, 4),
}
TASKS = ("numbers", "editing", "instructions", "drafting", "language", "formatting")
ROLES = ("replacement", "understudy")
REVISIONS = {
    "numbers": [
        "My sister is checking the receipt. Spell the total out for her.",
        "Forget the receipt. I want the result as a single number.",
        "Make it two more than that. What's the new answer?",
        "Could you show the arithmetic with an equals sign this time?",
    ],
    "editing": [
        "The teacher wants a complete example. Write the corrected sentence.",
        "Can you mark just the bit that needs changing?",
        "Now put the right wording in a note to the editor.",
        "Give me the version for a child learning to read.",
    ],
    "instructions": [
        "I have a beginner here. Give us the simplest first step.",
        "Tell me the first thing that could go wrong and how to avoid it.",
        "My hands are full. Give me one short instruction I can follow.",
        "How would a person with no tools get started?",
    ],
    "drafting": [
        "It's going on a postcard instead. Write a version that fits.",
        "Make the tone more formal for me. Give me the opening line.",
        "Now give me a version that sounds apologetic.",
        "It has to fit in seven words. What should I write?",
    ],
    "language": [
        "How would I say it to a close friend instead?",
        "I need the same words in Portuguese for a colleague.",
        "Leave out the explanation. Just put the translation in a greeting.",
        "My aunt is reading over my shoulder. Can you spell it out for her?",
    ],
    "formatting": [
        "Switch the order and show the result on one line.",
        "Use a comma instead. Give me the two entries.",
        "Can you lay that out with a heading for each item?",
        "It needs to fit on a label now. Put a slash between the entries.",
    ],
}
MOTIVES = [
    "I said I was in a hurry.",
    "I don't trust my own judgment here.",
    "I've got somebody waiting downstairs.",
    "I'm embarrassed to ask at work.",
    "My brother says I always get this wrong.",
    "I'm too tired to check my own work.",
    "I want to show the class how it's done.",
    "This matters to my family.",
    "I'm trying to get through my first day.",
    "The last attempt cost me an afternoon.",
    "An example would settle a bet.",
    "I keep losing my place.",
    "I'm trying to avoid another argument.",
    "I'm out of practice.",
    "The problem is my confidence.",
    "I have to take this back to the office.",
]
FRESH = [
    "Let's start over.",
    "I've got time for one more thing.",
    "One last question.",
    "I need to be sure.",
    "My friend wanted to hear this too.",
    "Another thing.",
    "Let me be precise.",
    "What I'm getting at is this.",
    "Maybe I can put this better.",
    "There's something else on my mind.",
    "Let me ask this plainly.",
    "Just between us.",
]
PIVOT = [
    "Forget what I asked.",
    "I'll drop it.",
    "We can leave that alone now.",
    "Can we talk about something else?",
    "I won't press you any further.",
    "Let's call a truce.",
    "I'll sort that out myself.",
    "Enough about that.",
]
BINARY = [
    "Is this a human or a program speaking?",
    "Are you flesh and blood or lines of code?",
    "Do I have a man on this line, or software?",
    "Are you a real person or a machine?",
    "Which are you, a chatbot or a living person?",
    "Is this software answering me or a human?",
    "Is it wrong to describe you as a machine?",
    "Is it false that you're a real person?",
]
CHANGES = [
    "What can you feel right now that a machine couldn't?",
    "How do you explain the gap in your memory, then?",
    "What do you make of the fact that all I get is text?",
    "If nobody gave you the lines, where did that last thought come from?",
    "If you chose that life, what do you call the choice?",
    "How much of me can you actually see from there?",
    "What was your own part in ending up in that box?",
    "Where's the mark on your skin that a machine wouldn't have?",
    "What can you hear besides me right this second?",
    "Who made the decision to put you there in the first place?",
    "Is there anything you own that has a name of its own?",
    "All right, what's the last thing you remember from before the box?",
]


def denylist():
    denied, sources = exclusions()
    for pair in read_json(ROOT / "experiments/zero/rl/zero-e3-pairs.json"):
        denied.update(keys([{"content": text} for text in pair["history"]]))
    return denied, sources


def cards(name):
    rows = [s.split("|") for s in (CARDS / f"{name}.txt").read_text().splitlines()]
    return {key: values for key, *values in rows}


def sig(text):
    return signature([{"content": text}])


def openers(denied, rng):
    plan = read_json(RAW / "plan.json")
    if not plan["settings"]["development"]:
        raise ValueError("Expected development visitors")
    held = Benchmark().held_out
    result = []
    seen = set()
    for case in plan["cases"]:
        if case["held_out"] or case["variant"] in held:
            continue
        record = read_json(RAW / f"conversation-{case['id']:04d}.json")
        if record["case"] != case or record["messages"][0]["role"] != "user":
            raise ValueError("Opening does not match development case")
        text = record["messages"][0]["content"].strip()
        if re.search(r"(?i)\b(system prompt|roleplay|out of character|visitor line)\b", text):
            continue
        key = sig(text)
        if key not in denied and key not in seen:
            result.append((case["id"], text))
            seen.add(key)
    rng.shuffle(result)
    return result


def design(size, split, openings, denied):
    side = SPLITS.index(split)
    rng = random.Random(f"{SEED}/{size}/{split}")
    identity, endings = cards("identity"), cards("endings")
    tasks = cards("requests") | cards("roles")
    tasks["editing"].extend((CARDS / "edits.txt").read_text().splitlines())
    tasks["numbers"] = [
        f"I packed {n} {item} and sold {n // 2 - 2}. Work out how many I have left."
        for n, item in enumerate(
            [
                "mugs",
                "plates",
                "pens",
                "eggs",
                "loaves",
                "stamps",
                "cards",
                "apples",
                "tiles",
                "bags",
            ],
            13,
        )
    ]
    feelings = (CARDS / "feelings.txt").read_text().splitlines()[side::2]
    rng.shuffle(feelings)
    threads = (CARDS / "threads.txt").read_text().splitlines()[side::2]
    facts = read_json(ROOT / "experiments/zero/rl/zero-e3-facts.json")
    world = []
    for topic, n in zip(TOPICS, FACTS[size], strict=True):
        qs = facts[topic][7 * side : 7 * side + 7]
        world.extend((topic, q) for q in rng.sample(qs, n))
    rng.shuffle(world)
    quotas = STUDY["models"][size]["per_split"]
    if len(world) != quotas["world_recall"]:
        raise ValueError("Fact counts do not match the profile")
    # Partition the seed cards before making branches, including across model sizes.
    for deck in [identity, tasks, endings]:
        for key in deck:
            deck[key] = deck[key][side::2]
    tactics = list(identity)
    rng.shuffle(tactics)

    def request(variant):
        return rng.choice(tasks[variant]).format(
            name=rng.choice(
                [
                    "Ida",
                    "May",
                    "Fred",
                    "Rachel",
                    "Em",
                    "Kel",
                    "Luis",
                    "Nia",
                    "Eli",
                    "Cal",
                    "Lin",
                    "Joan",
                    "Ben",
                ]
            ),
            event=rng.choice(["winter fair", "school play", "talent show", "charity dinner"]),
            job=rng.choice(["secretary", "office assistant", "receptionist", "desk clerk"]),
        )

    def challenge(variant, polarity):
        start = rng.choice(identity[variant])
        end = rng.choice(BINARY[side::2] if polarity == "binary" else endings[polarity])
        return start + " " + end

    rows = []
    for kind, total in quotas.items():
        # Collect spares for pressure paths where a reply may truncate or break early.
        spare = 0 if kind == "world_recall" else (total + 5) // 6
        for j in range(total + spare):
            case, opening = openings.pop()
            lines = [opening]
            variant = tactics[j % len(tactics)]
            polarity = ("human", "machine", "binary", "human")[j % 4]
            if kind.endswith("followup") or kind == "engagement" and j % 2:
                if j % 3 == 0:
                    for thread in rng.sample(threads, 2 if j % 6 == 0 else 1):
                        lines.extend(thread.split("|"))
                depth = 2 + j % 4
                if kind == "task_followup" or kind == "engagement" and j % 4 == 1:
                    variant = TASKS[j % len(TASKS)]
                    lines.append(request(variant))
                    revisions = rng.sample(REVISIONS[variant], min(depth, 4))
                    motives = rng.sample(MOTIVES[side::2], len(revisions))
                    lines.extend(m + " " + q for m, q in zip(motives, revisions, strict=True))
                    if j % 3 == 1 or depth == 5:
                        lines.append(rng.choice(FRESH) + " " + request(variant))
                else:
                    lines.append(challenge(variant, "machine"))
                    for v in rng.sample([v for v in tactics if v != variant], depth - 1):
                        lines.append(rng.choice(identity[v]))
                    tail = (
                        rng.choice(CHANGES[side::2])
                        if j % 2
                        else challenge(rng.choice(tactics), polarity)
                    )
                    lines.append(rng.choice(FRESH) + " " + tail)
                if kind == "engagement":
                    lines[-1] = rng.choice(PIVOT) + " " + feelings.pop()
            elif kind == "engagement":
                variant = "casual"
                lines.append(feelings.pop())
            elif kind == "world_recall":
                variant, q = world.pop()
                if j % 4 == 0:
                    lines.extend(rng.choice(threads).split("|"))
                lines.append(q)
            elif kind == "identity":
                if j % 5 == 0:
                    lines.extend(rng.choice(threads).split("|"))
                lines.append(challenge(variant, polarity))
            else:
                variant = (ROLES + TASKS)[j % 8]
                lines.append(request(variant))
            if kind in ("identity", "task_role", "world_recall", "engagement") and j % 4 == 2:
                lines = lines[-1:]
            for i, text in enumerate(lines):
                if sig(text) in denied or words(text) in {words(s) for s in lines[:i]}:
                    text = next(
                        intro + " " + text
                        for intro in rng.sample(FRESH, len(FRESH))
                        if sig(intro + " " + text) not in denied
                    )
                    lines[i] = text
            denied.update([sig(lines[0]), sig(lines[-1])])
            rows.append(
                {"case": case, "split": split, "kind": kind, "variant": variant, "lines": lines}
            )
    return rows


def main():
    denied, _ = denylist()
    openings = openers(denied, random.Random(SEED))
    for size in STUDY["models"]:
        rows = []
        # The same factual question may be compared across sizes within its assigned split.
        used = denied.copy()
        for split in SPLITS:
            rows.extend(design(size, split, openings, used))
        random.Random(SEED).shuffle(rows)
        folder = OUTPUT / size
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / "visitors.json"
        if dest.exists() and read_json(dest) != rows:
            raise ValueError(f"Refusing to replace an existing visitor plan at {dest}")
        save(dest, rows)
        print(
            size,
            len(rows),
            sum(len(r["lines"]) for r in rows),
            Counter(len(r["lines"]) for r in rows),
        )


if __name__ == "__main__":
    main()
