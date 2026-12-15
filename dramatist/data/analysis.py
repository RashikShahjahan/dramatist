"""Corpus measurements, computed only over character replies."""

import math
import re
import zlib
from collections import Counter

import numpy as np


def words(text):
    return re.findall(r"\w+(?:['’]\w+)*", text.casefold())


def ngrams(tokens, n):
    return zip(*(tokens[i:] for i in range(n)))


def counts(text):
    tokens = words(text)
    return [Counter(ngrams(tokens, n)) for n in range(1, min(4, len(tokens)) + 1)]


def bleu(candidate, references):
    """Unsmoothed BLEU up to order four, with clipped multi-reference counts."""
    if not candidate or not references:
        return 0.0
    size = candidate[0].total()
    lengths = [r[0].total() for r in references if r]
    if not lengths:
        return 0.0
    closest = min(lengths, key=lambda n: (abs(n - size), n))
    log_score = min(0, 1 - closest / size)
    for order, grams in enumerate(candidate):
        matches = 0
        for gram, count in grams.items():
            limit = max((r[order][gram] for r in references if len(r) > order), default=0)
            matches += min(limit, count)
        if not matches:
            return 0.0
        log_score += math.log(matches / grams.total()) / len(candidate)
    return math.exp(log_score)


def compression(text):
    data = text.encode("utf-8")
    return len(zlib.compress(data)) / len(data) if data else None


def replay(sim, seed, messages):
    """Replay once. Prefixes have identical activations and mood through the cut."""
    state = sim.initialize(seed)
    for user, reply in zip(messages[::2], messages[1::2]):
        turn = sim.step(state, user["content"])
        state = turn.state
        yield (
            turn.hot,
            turn.rendered,
            sim.uptake(turn, reply["content"]),
            state.valence,
            state.arousal,
        )


def length_stats(lengths):
    if not lengths:
        return {}
    p10, median, p90 = np.percentile(lengths, [10, 50, 90])
    mean = float(np.mean(lengths))
    return {
        "mean": mean,
        "median": float(median),
        "p10": float(p10),
        "p90": float(p90),
        "max": max(lengths),
        "cv": float(np.std(lengths) / mean) if mean else None,
        "p90_over_p10": float(p90 / p10) if p10 else None,
    }


class Corpus:
    def __init__(self, sim):
        self.sim = sim
        self.conversations = 0
        self.replies = []
        self.scores = []
        self.activated = Counter()
        self.rendered = Counter()
        self.uptake = Counter()
        self.moods = set()
        self.vector_sum = None

    def add(self, replies, grams, trace, vector):
        self.conversations += 1
        self.replies.extend(replies)
        if vector is not None:
            self.vector_sum = vector.copy() if self.vector_sum is None else self.vector_sum + vector
        if len(grams) > 1:
            for i, candidate in enumerate(grams):
                self.scores.append(bleu(candidate, grams[:i] + grams[i + 1 :]))
        for hot, rendered, uptake, valence, arousal in trace:
            self.activated.update(hot)
            self.rendered.update(rendered)
            self.uptake.update(uptake)
            self.moods.add(tuple(min(7, int((x + 1) * 4)) for x in (valence, arousal)))

    def report(self):
        anchors = [k for k, mood in zip(self.sim.ids, self.sim.moods) if mood.any()]
        coverage = {
            "activated": len(self.activated),
            "rendered": len(self.rendered),
            "uptake": len(self.uptake),
            "total_nodes": len(self.sim.ids),
            "mood_anchors": sum(k in self.activated for k in anchors),
            "total_anchors": len(anchors),
            "mood_cells": len(self.moods),
            "total_cells": 64,
            "nodes": {
                key: {
                    "activated": self.activated[key],
                    "rendered": self.rendered[key],
                    "uptake": self.uptake[key],
                    "uptake_rate": self.uptake[key] / self.rendered[key]
                    if self.rendered[key]
                    else None,
                }
                for key in self.sim.ids
            },
        }
        n = self.conversations
        distance = None
        if self.vector_sum is not None and n > 1:
            # Squared length of the sum includes all pairwise dots and n self dots.
            distance = max(0.0, 1 - float(self.vector_sum @ self.vector_sum - n) / (n * (n - 1)))
        tokens = [words(reply) for reply in self.replies]
        lengths = [len(row) for row in tokens]
        distinct = {}
        for order in range(1, 5):
            total = sum(max(0, size + 1 - order) for size in lengths)
            unique = len({gram for row in tokens for gram in ngrams(row, order)})
            distinct[f"distinct_{order}"] = unique / total if total else None
        return dict(
            conversations=n,
            replies=len(lengths),
            words=length_stats(lengths),
            **distinct,
            self_bleu=float(np.mean(self.scores)) if self.scores else None,
            compression=compression("\n".join(self.replies)),
            embedding_distance=distance,
            coverage=coverage,
        )
