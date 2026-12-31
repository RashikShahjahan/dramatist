"""Growing semantic memory. Each step returns a new, serializable graph."""

import random
import re
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .character import Config
from .embeddings import SentenceEncoder

Unit = Annotated[float, Field(ge=0, le=1)]
Coordinate = Annotated[float, Field(ge=-1, le=1)]
Origin = Literal["thought", "inference", "invention", "observation"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Mood(Record):
    valence: Coordinate
    arousal: Coordinate

    def pair(self):
        return np.array([self.valence, self.arousal])


class Settings(Record):
    rest: Mood
    novelty_threshold: Unit
    link_floor: Unit
    retention: Unit
    spread: Unit
    mood_gain: Unit
    mood_inertia: Unit
    drift: Unit
    recall_count: int = Field(ge=1)
    recent_count: int = Field(ge=1)
    search_url: str

    @model_validator(mode="after")
    def thresholds(self):
        if not 0 < self.link_floor < 1 - self.novelty_threshold:
            raise ValueError("Every close match must qualify for a link")
        return self


class Experience(Record):
    text: str = Field(pattern=r"\S")
    origin: Origin
    url: str | None = None


class Memory(Record):
    text: str
    origin: Origin
    sources: tuple[str, ...]
    formed: int
    mood: Mood
    embedding: tuple[float, ...]
    # Each undirected edge is saved once, on its newer endpoint.
    links: dict[int, Unit]

    def visible(self):
        return self.model_dump(include={"text", "origin", "sources"}, mode="json")


class Change(Record):
    index: int
    created: bool
    novelty: float
    conflicts: tuple[int, ...] = ()


class Graph(Record):
    nodes: tuple[Memory, ...] = ()
    activation: tuple[Unit, ...] = ()
    recalled: tuple[int, ...] = ()
    mood: Mood


_NEGATION = re.compile(r"\b(?:no|not|never|cannot|neither|without|none|nothing)\b|n['’]t\b")
_QUANTITY = re.compile(
    r"[-+]?\d+(?:[.,]\d+)*%?|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|half|double|twice)\b"
)


def qualifiers(text):
    text = text.casefold()
    return len(_NEGATION.findall(text)), _QUANTITY.findall(text)


def associate(nodes, experience, vector, valence, step, settings):
    """Update a working copy of the node list and return the direct stimulation."""
    scores = np.clip([np.dot(n.embedding, vector) for n in nodes], -1, 1)
    novelty = 1 - float(scores.max()) if nodes else 1.0
    related = {int(i): float(scores[i]) for i in np.flatnonzero(scores >= settings.link_floor)}
    stimulus = np.where(scores >= settings.link_floor, scores, 0.0)
    signature = qualifiers(experience.text)
    conflicts = []
    matches = []
    for i in related:
        node = nodes[i]
        if node.origin != experience.origin:
            continue
        if qualifiers(node.text) != signature:
            # Also notice near contradictions just below the repeat cutoff.
            if scores[i] >= min(0.75, 1 - settings.novelty_threshold):
                conflicts.append(i)
                stimulus[i] = 1
        elif 1 - scores[i] <= settings.novelty_threshold:
            matches.append(i)

    if matches:
        index = max(matches, key=scores.__getitem__)
        node = nodes[index]
        if experience.url and experience.url not in node.sources:
            nodes[index] = node.model_copy(update={"sources": (*node.sources, experience.url)})
        stimulus[index] = 1
    else:
        index = len(nodes)
        arousal = -0.5 + min(novelty, 1) + 0.5 * abs(valence) + 0.5 * bool(conflicts)
        nodes.append(
            Memory(
                text=experience.text,
                origin=experience.origin,
                sources=(experience.url,) if experience.url else (),
                formed=step,
                mood=Mood(valence=valence, arousal=min(1, arousal)),
                embedding=tuple(vector),
                links=related,
            )
        )
        stimulus = np.append(stimulus, 1.0)
    return Change(index=index, created=not matches, novelty=novelty, conflicts=conflicts), stimulus


def spread(nodes, activation, fraction):
    """Send a fraction to neighbours in proportion to edge weight, once per thought."""
    totals = np.zeros(len(nodes))
    for i, node in enumerate(nodes):
        for j, weight in node.links.items():
            totals[i] += weight
            totals[j] += weight
    outgoing = fraction * activation
    result = np.where(totals > 0, activation - outgoing, activation)
    for i, node in enumerate(nodes):
        for j, weight in node.links.items():
            result[i] += outgoing[j] * weight / totals[j]
            result[j] += outgoing[i] * weight / totals[i]
    return np.clip(result, 0, 1)


def sample(activation, changes, count, rng):
    # Surface the strongest possible contradiction first. Draw the rest without replacement.
    conflicts = [i for change in changes for i in change.conflicts if activation[i] > 0]
    chosen = [max(conflicts, key=activation.__getitem__)] if conflicts else []
    weights = activation.copy()
    weights[chosen] = 0
    while len(chosen) < count and weights.any():
        index = rng.choices(range(len(weights)), weights=weights, k=1)[0]
        chosen.append(index)
        weights[index] = 0
    return tuple(chosen)


class Subconscious:
    def __init__(self, settings, *, embed=None, sentiment=None):
        self.settings = settings
        if embed is None:
            config = Config()
            embed = SentenceEncoder(config.model, config.revision, config.max_length).document
        if sentiment is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            analyzer = SentimentIntensityAnalyzer()

            def sentiment(text):
                return analyzer.polarity_scores(text)["compound"]

        self.embed = embed
        self.sentiment = sentiment

    def advance(self, graph, experiences, *, seed, step):
        c = self.settings
        nodes = list(graph.nodes)
        mood = graph.mood.pair()
        activation = np.array(graph.activation) * c.retention
        changes = []
        for item in experiences:
            vector = np.asarray(self.embed(item.text), dtype=float)
            norm = np.linalg.norm(vector)
            if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
                raise ValueError("Invalid experience embedding")
            change, stimulus = associate(
                nodes, item, vector / norm, self.sentiment(item.text), step, c
            )
            changes.append(change)
            if change.created:
                activation = np.append(activation, 0.0)
            anchors = np.array([n.mood.pair() for n in nodes])
            alignment = 1 - np.linalg.norm(anchors - mood, axis=1) / np.sqrt(8)
            activation += stimulus * (1 + c.mood_gain * alignment)
        activation = spread(nodes, activation, c.spread)
        recalled = sample(activation, changes, c.recall_count, random.Random(f"{seed}/{step}"))
        surfaced = sorted({x.index for x in changes if x.created}.union(recalled))
        if surfaced:
            target = np.mean([nodes[i].mood.pair() for i in surfaced], axis=0)
            mood = c.mood_inertia * mood + (1 - c.mood_inertia) * target
        mood = np.clip((1 - c.drift) * mood + c.drift * c.rest.pair(), -1, 1)
        return Graph(
            nodes=nodes,
            activation=activation.tolist(),
            recalled=recalled,
            mood=Mood(valence=mood[0], arousal=mood[1]),
        ), tuple(changes)
