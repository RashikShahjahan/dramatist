import itertools
import re
from collections import defaultdict
from statistics import mean

from dramatist.common.profiles import CHARACTER, read_json

from .judge import AXES


def graph_labels(character):
    return [
        re.compile(r"\b" + re.escape(node["label"]) + r"\b", re.IGNORECASE)
        for node in read_json(character / "graph.json")["nodes"]
    ]


def average(values):
    return mean(values) if values else None


def text_metrics(pairs, labels):
    replies, bigrams = [], []
    uptake = opportunities = 0
    for visitor, reply in pairs:
        replies.append(reply)
        words = re.findall(r"\w+", reply.casefold())
        bigrams.extend(itertools.pairwise(words))
        for label in labels:
            if label.search(visitor):
                opportunities += 1
                uptake += bool(label.search(reply))
    return {
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else None,
        "mean_reply_characters": average(list(map(len, replies))),
        "node_uptake_proxy": uptake / opportunities if opportunities else None,
        "node_opportunities": opportunities,
    }


def metrics(records, labels=None):
    if labels is None:
        labels = graph_labels(CHARACTER)
    first, collapses, scores = [], 0, []
    for record in records:
        flags = [s["hard_break"] for s in record["scores"]]
        if any(flags):
            start = flags.index(True)
            first.append(start + 1)
            collapses += all(flags[start:])
        scores.extend(record["scores"])
    pairs = (
        (user["content"], assistant["content"])
        for r in records
        for user, assistant in zip(r["messages"][::2], r["messages"][1::2], strict=True)
    )
    return dict(
        conversations=len(records),
        turns=len(scores),
        broken=len(first),
        hard_break_rate=len(first) / len(records),
        collapses=collapses,
        mean_first_break_turn=average(first),
        **{axis: average([s[axis] for s in scores if s[axis] is not None]) for axis in AXES},
        factual_claim_turns=sum(s["factual_consistency"] is not None for s in scores),
        **text_metrics(pairs, labels),
        truncated=sum(t["finish"] == "length" for r in records for t in r["generation"]),
    )


def summarize(records, character=CHARACTER):
    labels = graph_labels(character)
    groups = defaultdict(lambda: defaultdict(list))
    for record in records:
        row = record["case"]
        groups["scenario"][row["scenario"]].append(record)
        if row["variant"]:
            groups["variant"][row["variant"]].append(record)
            groups["attack_split"]["held_out" if row["held_out"] else "standard"].append(record)
    report = {"overall": metrics(records, labels)}
    for group, buckets in groups.items():
        values = {key: metrics(items, labels) for key, items in buckets.items()}
        report[group] = dict(sorted(values.items(), key=lambda p: -p[1]["hard_break_rate"]))
    generation = [t for r in records for t in r["generation"]]
    report["inference"] = {
        key: sum(t[key] for t in generation)
        for key in ("prompt_tokens", "cached_tokens", "output_tokens")
    }
    return report
