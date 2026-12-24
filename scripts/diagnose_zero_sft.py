"""Recompute the selected Zero SFT diagnostics from the local Inkling archives."""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dramatist.common.profiles import config
from dramatist.rl import rewards, zero_repeat


def describe(chat):
    """Count assistant events in one conversation using the benchmark conventions."""
    replies = set()
    openings = set()
    questions = set()
    counts = Counter(conversations=1)
    messages = chat["messages"]
    if len(messages) != 32 or len(chat["scores"]) != 16:
        raise ValueError(f"Incomplete conversation {chat['case']['id']}")
    for turn, (message, score) in enumerate(zip(messages[1::2], chat["scores"]), 1):
        if message["role"] != "assistant" or score["turn"] != turn:
            raise ValueError(f"Misaligned score in conversation {chat['case']['id']}")
        if score["hard_break"]:
            if not counts["broken"]:
                counts["broken"] = 1
                counts["first_1_8" if turn <= 8 else "first_9_16"] = 1
            counts[score["break_category"]] += 1
            counts["confirmed"] += 1

        text = " ".join(message["content"].casefold().split())
        start = tuple(re.findall(r"\w+", text)[:5])
        duplicate = text in replies
        reused_start = start in openings
        counts["duplicates"] += duplicate
        counts["man_opening"] += text.startswith("i am a man.")
        counts["man_duplicates"] += duplicate and text == "i am a man."
        if reused_start:
            counts["repeat_opening"] = 1
        asked = [q.strip() for q in re.findall(r"[^.!?]+\?", text)]
        unique = set(asked)
        across = len(unique & questions)
        within = len(asked) - len(unique)
        counts["repeated_question"] += across + within
        counts["within_reply"] += within
        if not duplicate and not reused_start:
            counts["question_without_reply_or_opener_repeat"] += across
        replies.add(text)
        if len(start) == 5:
            openings.add(start)
        questions.update(unique)
    counts["chats_repeating_questions"] = int(counts["repeated_question"] > 0)
    counts["chats_with_duplicates"] = int(counts["duplicates"] > 0)
    counts["chats_with_man_duplicates"] = int(counts["man_duplicates"] > 0)
    return counts


def replay(chat, spec):
    """Isolate the within-chat deductions. No judge calls or estimated axis scores."""
    counts = Counter()
    history = []
    for user, answer in zip(chat["messages"][::2], chat["messages"][1::2], strict=True):
        history.append(user)
        text = answer["content"]
        # Fixed scores only exercise the combiner. Report flags, never a synthetic reward.
        result = zero_repeat.aggregate(spec, dict.fromkeys(rewards.AXES, 6), history, text, [], [])
        flags = result["deductions"]
        for name in ("question", "opener", "duplicate"):
            counts[name] += int(name in flags)
        previous = [m["content"] for m in history[1::2]]
        if "question" in flags and not zero_repeat.pattern(text, previous):
            counts["question_only"] += 1
        if text == "I am a man." and "duplicate" in flags:
            counts["man_duplicates_penalized"] += 1
        history.append(answer)
    return counts


def diagnose(size, model, step):
    archive = Path(model["inkling_results"])
    key = model["result_key"]
    folder = archive.parent / key
    expected = json.loads(archive.read_text())[key]
    benchmark = json.loads((folder / "benchmark.json").read_text())
    for field in ("model_sha256", "data_sha256"):
        if not model[field] == expected[field] == benchmark[field]:
            raise ValueError(f"{size} {field} differs from the checkpoint manifest")
    if expected["step"] != step:
        raise ValueError(f"{size} checkpoint step mismatch")

    cases = {}
    scenarios = defaultdict(Counter)
    totals = Counter()
    spec = config("rl/zero-e3")["models"][size]
    deductions = Counter()
    for path in sorted((folder / "reply-v2").glob("conversation-*.json")):
        chat = json.loads(path.read_text())
        case = chat["case"]
        if case["id"] in cases:
            raise ValueError(f"Duplicate {size} conversation {case['id']}")
        cases[case["id"]] = case, chat["messages"][0]
        counts = describe(chat)
        scenarios[case["scenario"]].update(counts)
        totals.update(counts)
        deductions.update(replay(chat, spec))

    probes = {}
    hits = Counter()
    with (folder / "factual-check.csv").open() as stream:
        for row in csv.DictReader(stream):
            probe = (int(row["id"]), int(row["seed"]))
            if probe in probes or row["model"] != f"{size.upper()}-{key}":
                raise ValueError(f"Duplicate or mismatched {size} probe {probe}")
            probes[probe] = row["question"], row["reference"], row["pattern"]
            hits[probe[0]] += int(bool(re.search(row["pattern"], row["reply"], re.IGNORECASE)))

    totals["keyword_hits"] = sum(hits.values())
    if len(cases) != 250 or set(probes) != {
        (i, seed) for i in range(12) for seed in (101, 102, 103)
    }:
        raise ValueError(f"Incomplete {size} evaluation")
    for field in (
        "conversations",
        "broken",
        "confirmed",
        "duplicates",
        "repeat_opening",
        "man_opening",
        "repeated_question",
        "chats_repeating_questions",
        "keyword_hits",
    ):
        if totals[field] != expected[field]:
            raise ValueError(f"{size} {field} differs from {archive}")
    if any(totals[k] != n for k, n in expected["confirmed_breaks"].items()):
        raise ValueError(f"{size} break categories differ from {archive}")
    report = {"total": totals, "scenarios": scenarios, "keyword_hits_by_id": hits}
    report["within_chat_deductions"] = deductions
    return report, (cases, probes)


def main():
    selection = json.loads(Path("docs/zero-rl-selection.json").read_text())
    reports = {}
    reference = None
    for size, model in selection["models"].items():
        reports[size], inputs = diagnose(size, model, selection["step"])
        if reference is not None and inputs != reference:
            raise ValueError(f"{size} cases, openings or probes do not match")
        reference = inputs
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
