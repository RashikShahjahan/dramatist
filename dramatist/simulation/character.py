"""Construct the character-side system prompt and trace one turn at a time."""

import json
import math
import random
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from dramatist.common.profiles import CHARACTER, read_json
from dramatist.common.profiles import config as load_config

from .graph import transitions, walk
from .mood import update_mood

DEFAULT_PROMPT = """{core}
You feel {mood} and {energy}.

Memories that come to mind. Draw on them only when relevant.
{associations}

{style}"""


def simulation_settings(character):
    path = character / "simulation.json"
    defaults = load_config("generation/simulation")
    return defaults | read_json(path) if path.exists() else defaults


STOP_WORDS = {
    "a",
    "an",
    "and",
    "at",
    "away",
    "before",
    "after",
    "in",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
}


@dataclass(frozen=True)
class Config:
    """Reconstruction choices, except for the published four walk steps."""

    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    max_length: int = 256
    keywords_only: bool = False
    keyword_weight: float = 1.0
    semantic_source: str = "both"
    semantic_floor: float = 0.30
    semantic_ceiling: float = 0.75
    uptake_threshold: float = 0.50
    initial_nodes: int = 3
    initial_activation: float = 0.25
    initial_mood_std: float = 0.35
    retention: float = 0.65
    spread: float = 0.25
    hot_threshold: float = 0.05
    mood_gain: float = 0.5
    mood_source: str = "walk"
    mood_inertia: float = 0.75
    neutral_retention: float = 0.95
    mood_threshold: float = 0.2
    walks: int = 1
    steps: int = 4
    walk_temperature: float = 1.0

    @classmethod
    def load(cls, path=None, *, keywords_only=False, character=CHARACTER):
        options = json.loads(Path(path).read_text()) if path else {}
        if not isinstance(options, dict):
            raise TypeError("Expected a JSON object")
        if keywords_only:
            options["keywords_only"] = True
        settings = simulation_settings(character)["settings"] | options
        if "initial_nodes" not in settings:
            count = len(read_json(character / "graph.json")["nodes"])
            settings["initial_nodes"] = min(cls.initial_nodes, count)
        return cls(**settings)

    def __post_init__(self):
        ranges = {
            "semantic_floor": (-1, 1),
            "semantic_ceiling": (-1, 1),
            "uptake_threshold": (-1, 1),
            "initial_mood_std": (0, math.inf),
            "walk_temperature": (0, math.inf),
            "mood_gain": (0, 700),  # keep exp(gain) finite
        }
        for field in fields(self):
            key = field.name
            value = getattr(self, key)
            if field.type is float:
                low, high = ranges.get(key, (0, 1))
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not low <= value <= high
                ):
                    raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
            elif type(value) is not field.type:
                raise ValueError(f"{key} must be a {field.type.__name__}")
        if self.max_length < 3 or self.initial_nodes < 0 or self.walks < 1 or self.steps < 0:
            raise ValueError(
                "Require max_length >= 3, initial_nodes >= 0, walks >= 1 and steps >= 0"
            )
        if self.walk_temperature == 0:
            raise ValueError("walk_temperature must be positive")
        if self.semantic_source not in ("labels", "descriptions", "both"):
            raise ValueError("semantic_source must be labels, descriptions or both")
        if self.semantic_floor >= self.semantic_ceiling:
            raise ValueError("semantic_floor must be below semantic_ceiling")
        if self.mood_source not in ("walk", "hot", "matches"):
            raise ValueError("mood_source must be walk, hot or matches")


@dataclass(frozen=True)
class State:
    seed: int
    turn: int
    activation: dict[str, float]
    valence: float
    arousal: float


@dataclass(frozen=True)
class Turn:
    state: State
    message: str
    keywords: list[str]
    similarities: dict[str, float]
    hot: list[str]
    walks: list[list[str]]
    rendered: list[str]
    base_words: int
    target_words: int
    system_prompt: str

    def messages(self, history):
        """Give the character teacher this turn's private prompt and the public dialogue."""
        if (
            len(history) != 2 * self.state.turn - 1
            or history[-1]["content"] != self.message
            or any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(history))
        ):
            raise ValueError("Expected alternating dialogue ending with the current partner turn")
        return [{"role": "system", "content": self.system_prompt}, *history]


def sample_length(rng, arousal, settings=None):
    settings = settings or simulation_settings(CHARACTER)
    low, high = rng.choices(
        tuple(map(tuple, settings["lengths"])), weights=tuple(settings["weights"])
    )[0]
    base = rng.randint(low, high)
    multiplier = min(1.5, max(0.5, 1 + 0.5 * arousal))
    return base, max(1, round(base * multiplier))


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s]


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - STOP_WORDS


class CharacterSimulator:
    def __init__(self, character=CHARACTER, config=None, encoder=None):
        self.character = character = Path(character)
        self.settings = simulation_settings(character)
        self.config = config = config or Config.load(character=character)
        prompt = character / "prompt.md"
        self.template = prompt.read_text().rstrip() if prompt.exists() else DEFAULT_PROMPT
        self.core = (character / "core.md").read_text()
        self.style = (character / "style.md").read_text()
        if not self.core.strip() or not self.style.strip() or not self.template.strip():
            raise ValueError("Character core, style and prompt must be nonempty")
        graph = read_json(character / "graph.json")
        nodes = graph["nodes"]
        if len(nodes) < 2 or any(
            not isinstance(n.get(k), str) or not n[k].strip()
            for n in nodes
            for k in ("id", "label", "description")
        ):
            raise ValueError(
                "graph.json requires at least two nodes with id, label and description"
            )
        self.ids = [n["id"] for n in nodes]
        self.index = {key: i for i, key in enumerate(self.ids)}
        count = len(nodes)
        if len(self.index) != count or count < config.initial_nodes:
            raise ValueError("Expected unique node IDs and enough nodes for initial_nodes")
        self.moods = np.array([[n["valence"], n["arousal"]] for n in nodes], dtype=float)
        if not np.all(np.abs(self.moods) <= 1):
            raise ValueError("Node moods must be in [-1, 1]")
        try:
            self.neighbours, self.transition = transitions(self.index, graph["edges"])
        except KeyError as exc:
            raise ValueError(f"Invalid graph.json edge or missing field {exc}") from exc
        labels = [n["label"] for n in nodes]
        self.descriptions = [n["description"] for n in nodes]
        self.patterns = [
            re.compile(r"\b" + re.escape(label) + r"\b", re.IGNORECASE) for label in labels
        ]
        self.content = [words(label) for label in labels]
        self.encoder = None
        if not config.keywords_only:
            if encoder is None:
                from .embeddings import SentenceEncoder

                encoder = SentenceEncoder(config.model, config.revision, config.max_length)
            self.encoder = encoder
            vectors = self._embed(labels + self.descriptions)
            self.labels = vectors[:count]
            self.topics = {
                "labels": self.labels,
                "descriptions": vectors[count:],
                "both": vectors,
            }[config.semantic_source]

    def _embed(self, texts):
        vectors = np.asarray(self.encoder(texts), dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or not norms.all():
            raise ValueError("Expected finite, nonzero sentence embeddings")
        return vectors / norms

    def _names(self, indices):
        return [self.ids[i] for i in indices]

    def initialize(self, seed=60704):
        rng = random.Random(seed)
        c = self.config
        activation = dict.fromkeys(self.ids, 0.0)
        for key in rng.sample(self.ids, c.initial_nodes):
            activation[key] = c.initial_activation
        mood = [max(-1, min(1, rng.gauss(0, c.initial_mood_std))) for _ in range(2)]
        return State(seed, 0, activation, *mood)

    def _match(self, message):
        c = self.config
        hits = np.array([bool(p.search(message)) for p in self.patterns])
        relevance = hits * c.keyword_weight
        similarities = {}
        if self.encoder is not None:
            vectors = self._embed(sentences(message))
            cosine = vectors @ self.topics.T
            # Maximum over sentences and, in "both" mode, labels and descriptions.
            scores = cosine.reshape(-1, len(self.ids)).max(axis=0)
            similarities = dict(zip(self.ids, scores.tolist()))
            scaled = (scores - c.semantic_floor) / (c.semantic_ceiling - c.semantic_floor)
            relevance = np.maximum(relevance, np.clip(scaled, 0, 1))
        return relevance, self._names(np.flatnonzero(hits)), similarities

    def _prompt(self, state, rendered, target):
        def describe(score, low, neutral, high):
            if abs(score) <= self.config.mood_threshold:
                return neutral
            return high if score > 0 else low

        mood = describe(state.valence, *self.settings["mood"])
        energy = describe(state.arousal, *self.settings["energy"])
        associations = "\n\n".join(self.descriptions[i] for i in rendered)
        unit = "word" if target == 1 else "words"
        return self.template.format(
            core=self.core,
            style=self.style,
            mood=mood,
            energy=energy,
            associations=associations,
            target=target,
            unit=unit,
        )

    def step(self, state, message):
        if not message.strip():
            raise ValueError("Expected a nonempty partner message")
        c = self.config
        relevance, keywords, similarities = self._match(message)
        previous = np.array([state.activation[key] for key in self.ids])
        mood = np.array([state.valence, state.arousal], dtype=float)
        gain = np.exp(c.mood_gain * (self.moods @ mood) / 2)
        stimulated = c.retention * previous + relevance * gain
        activation = np.clip(
            (1 - c.spread) * stimulated + c.spread * (stimulated @ self.transition), 0, 1
        )
        hot = np.flatnonzero((activation > 0) & (activation >= c.hot_threshold))

        # Separate streams keep length draws stable across walk experiments.
        key = f"{state.seed}/{state.turn}"
        rng = random.Random(key + "/walk")
        walks = [walk(rng, activation, hot, self.neighbours, c) for _ in range(c.walks)]
        rendered = list(dict.fromkeys(i for path in walks for i in path))
        mood = update_mood(mood, self.moods, rendered, hot, relevance, c)
        new = State(
            state.seed, state.turn + 1, dict(zip(self.ids, activation.tolist())), *mood.tolist()
        )
        base, target = sample_length(random.Random(key + "/length"), new.arousal, self.settings)
        return Turn(
            new,
            message,
            keywords,
            similarities,
            self._names(hot),
            [self._names(p) for p in walks],
            self._names(rendered),
            base,
            target,
            self._prompt(new, rendered, target),
        )

    def uptake(self, turn, reply):
        """Measure rendered nodes echoed in a reply without changing the next turn."""
        indices = [self.index[key] for key in turn.rendered]
        tokens = words(reply)
        matched = np.array([bool(self.content[i] & tokens) for i in indices])
        if self.encoder is not None and reply.strip():
            scores = self._embed(sentences(reply)) @ self.labels[indices].T
            matched |= scores.max(axis=0) >= self.config.uptake_threshold
        return [key for key, hit in zip(turn.rendered, matched) if hit]
