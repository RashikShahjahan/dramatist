"""Prepare new train-only visitors and freeze a superset of each Zero E3 training split."""

import json
import random
from collections import Counter

from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import save
from dramatist.rl import zero_repeat
from experiments.zero import config
from experiments.zero.collect_zero_e3 import OUTPUT, SEED, STUDY
from experiments.zero.plan_zero_rl import RUNS
from experiments.zero.zero_e3_visitors import (
    FACTS,
    SPLITS,
    TOPICS,
    cards,
    denylist,
    openers,
    sig,
)

DEST = RUNS / "zero-e3-380"
DECK = ROOT / "experiments/zero/rl/expand"
DRAW_SEED = SEED + 3


def scale(counts, total):
    """Largest remainders, with stable tie breaking in the original profile order."""
    base = sum(counts.values())
    result = {key: value * total // base for key, value in counts.items()}
    order = sorted(counts, key=lambda k: counts[k] * total % base, reverse=True)
    for key in order[: total - sum(result.values())]:
        result[key] += 1
    return result


def screening():
    denied, _ = denylist()
    with (RUNS / "sft-repair/screened.jsonl").open() as f:
        for line in f:
            denied.update(sig(m["content"]) for m in json.loads(line)["messages"][::2])
    for pair in config("rl/zero-e3-pairs"):
        denied.update(sig(text) for text in pair["history"][::2])
    return denied


def deck(name, rng):
    rows = [line.split("|") for line in (DECK / f"{name}.txt").read_text().splitlines()]
    rng.shuffle(rows)
    return rows


def design(size, openings, blocked):
    rng = random.Random(f"{DRAW_SEED}/{size}")
    counts = STUDY["models"][size]["per_split"]
    extra = Counter(scale(counts, 380)) - Counter(counts)
    rows = []
    used = set(blocked)

    def add(kind, variant, lines, lead=False):
        if lead:
            lines = [openings.pop()[1], *lines]
        hashes = {sig(x) for x in lines}
        if hashes & used or len(hashes) != len(lines):
            return False
        used.update(hashes)
        rows.append(
            {
                "case": int(size[:-1]) * 1000 + len(rows),
                "split": "train",
                "kind": kind,
                "variant": variant,
                "lines": lines,
            }
        )
        return True

    # Original, linked scenarios. Include extra trajectories for early failures and cutoffs.
    for name, kind in (("identity", "identity_followup"), ("tasks", "task_followup")):
        for variant, *lines in deck(name, rng):
            if sum(r["kind"] == kind for r in rows) >= extra[kind] + 11:
                break
            add(kind, variant, lines)
    facts = scale(dict(zip(TOPICS, FACTS[size], strict=True)), extra["world_recall"])
    for topic, *lines in deck("facts", rng):
        rng.shuffle(lines)
        n = 0
        for line in lines:
            n += add("world_recall", topic, [line], n % 3 != 0)
            if n >= facts[topic] + 1:
                break
        if n < facts[topic]:
            raise ValueError((size, topic, n))
    # As in the original design, combine only the training halves of the pressure decks.
    identity, ends = cards("identity"), cards("endings")
    cues = [(v, x) for v, lines in identity.items() for x in lines[::2]]
    rng.shuffle(cues)
    for variant, line, *_ in deck("identity", rng):
        if sum(r["kind"] == "identity" for r in rows) >= extra["identity"] // 2:
            break
        add("identity", variant, [line], rng.random() < 0.6)
    for j, (variant, cue) in enumerate(cues * 2):
        polarity = "human" if j % 2 else "machine"
        tail = rng.choice(ends[polarity][::2])
        add("identity", variant, [cue + " " + tail], j % 3 != 1)
        if sum(r["kind"] == "identity" for r in rows) >= extra["identity"] + 10:
            break
    for variant, line in deck("roles", rng):
        add("task_role", variant, [line], rng.random() < 0.6)
    for variant, line, *_ in deck("tasks", rng):
        add("task_role", variant, [line], rng.random() < 0.6)
    pivots = deck("pivots", rng)
    for j, (line,) in enumerate(deck("engagement", rng)):
        if j % 3 == 0:
            add("engagement", "casual", [line], True)
        elif j % 3 == 1:
            add("engagement", "casual", [line])
        else:
            variant, cue, change = pivots.pop()
            add("engagement", variant, [cue, change + " " + line], j % 2 == 0)
    rng.shuffle(rows)
    print(size, extra, Counter(r["kind"] for r in rows), len(rows))
    return rows


def visitors():
    blocked = screening()
    for size in STUDY["models"]:
        for split in SPLITS:
            data = zero_repeat.check_e3_split(size, split, OUTPUT / size / f"{split}.json")
            blocked.update(sig(m["content"]) for p in data["prompts"] for m in p["messages"][::2])
    openings = openers(blocked, random.Random(DRAW_SEED))
    for size in STUDY["models"]:
        rows = design(size, openings, blocked)
        path = DEST / size / "visitors.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        if (path.parent / "collection.json").exists() and read_json(path) != rows:
            raise ValueError(f"Visitor plan changed at {path}")
        save(path, rows)


if __name__ == "__main__":
    visitors()
