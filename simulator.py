"""Construct Zero's character-side system prompt and trace one turn at a time."""

import argparse
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

CHARACTER = Path(__file__).parent / "characters/zero"
# Moving Castles §3.2.3. These are targets in words, never token limits.
LENGTHS = ((1, 5), (6, 20), (25, 50), (60, 120), (150, 300))
SHARES = (30, 30, 20, 10, 10)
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
    def load(cls, path=None, *, keywords_only=False):
        options = json.loads(Path(path).read_text()) if path else {}
        if not isinstance(options, dict):
            raise TypeError("Expected a JSON object")
        if keywords_only:
            options["keywords_only"] = True
        return cls(**options)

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


def sample_length(rng, arousal):
    low, high = rng.choices(LENGTHS, weights=SHARES)[0]
    base = rng.randint(low, high)
    multiplier = min(1.5, max(0.5, 1 + 0.5 * arousal))
    return base, max(1, round(base * multiplier))


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s]


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - STOP_WORDS


class CharacterSimulator:
    def __init__(self, character=CHARACTER, config=Config(), encoder=None):
        self.config = config
        character = Path(character)
        self.core = (character / "core.md").read_text()
        self.style = (character / "style.md").read_text()
        graph = json.loads((character / "graph.json").read_text())
        nodes = graph["nodes"]
        self.ids = [n["id"] for n in nodes]
        self.index = {key: i for i, key in enumerate(self.ids)}
        count = len(nodes)
        if len(self.index) != count or count < config.initial_nodes:
            raise ValueError("Expected unique node IDs and enough nodes for initial_nodes")
        self.moods = np.array([[n["valence"], n["arousal"]] for n in nodes], dtype=float)
        if not np.all(np.abs(self.moods) <= 1):
            raise ValueError("Node moods must be in [-1, 1]")
        edges = np.zeros((count, count))
        for left, right in graph["edges"]:
            i, j = self.index[left], self.index[right]
            if i == j or edges[i, j]:
                raise ValueError(f"Invalid edge {left}, {right}")
            edges[i, j] = edges[j, i] = 1
        if not edges.any(axis=1).all():
            raise ValueError("Walks require neighbours for every node")
        self.neighbours = [np.flatnonzero(row) for row in edges]
        self.transition = edges / edges.sum(axis=1, keepdims=True)
        labels = [n["label"] for n in nodes]
        self.descriptions = [n["description"] for n in nodes]
        self.patterns = [
            re.compile(r"\b" + re.escape(label) + r"\b", re.IGNORECASE) for label in labels
        ]
        self.content = [words(label) for label in labels]
        self.encoder = None
        if not config.keywords_only:
            if encoder is None:
                from embeddings import SentenceEncoder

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

    def _walk(self, rng, activation, hot):
        def draw(candidates):
            weights = activation[candidates]
            peak = weights.max()
            if not peak:
                return rng.choice(candidates)
            weights = (weights / peak) ** (1 / self.config.walk_temperature)
            return rng.choices(candidates, weights=weights)[0]

        path = [draw(hot if len(hot) else np.arange(len(self.ids)))]
        for _ in range(self.config.steps):
            neighbours = self.neighbours[path[-1]]
            active = neighbours[activation[neighbours] >= self.config.hot_threshold]
            path.append(draw(active if len(active) else neighbours))
        return path

    def _prompt(self, state, rendered, target):
        def describe(score, low, neutral, high):
            if abs(score) <= self.config.mood_threshold:
                return neutral
            return high if score > 0 else low

        mood = describe(state.valence, "irritated", "even tempered", "content")
        energy = describe(state.arousal, "quiet", "alert", "restless")
        associations = "\n\n".join(self.descriptions[i] for i in rendered)
        unit = "word" if target == 1 else "words"
        return (
            f"{self.core}\nYou feel {mood} and {energy}.\n\n"
            "Things on your mind. Follow whatever interests you. "
            "You need not mention any of them.\n\n"
            f"{associations}\n\n{self.style}\nAim for about {target} {unit} in your next reply."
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
        walks = [self._walk(rng, activation, hot) for _ in range(c.walks)]
        rendered = list(dict.fromkeys(i for path in walks for i in path))
        source = {"walk": rendered, "hot": hot, "matches": np.flatnonzero(relevance)}[c.mood_source]
        anchors = self.moods[source]
        anchors = anchors[anchors.any(axis=1)]
        if len(anchors):
            mood = c.mood_inertia * mood + (1 - c.mood_inertia) * anchors.mean(axis=0)
        else:
            mood *= c.neutral_retention
        new = State(
            state.seed, state.turn + 1, dict(zip(self.ids, activation.tolist())), *mood.tolist()
        )
        base, target = sample_length(random.Random(key + "/length"), new.arousal)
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


def exchanges(args, transcript):
    if transcript is not None:
        messages = transcript["messages"]
        for i in range(0, len(messages), 2):
            user, *rest = messages[i : i + 2]
            if user["role"] != "user" or (rest and rest[0]["role"] != "assistant"):
                raise ValueError("Expected alternating user and assistant messages")
            yield user["content"], rest[0]["content"] if rest else None
    else:
        for message in args.messages or sys.stdin:
            if message.strip():
                yield message.strip(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="*", help="Partner turns, or one per line on stdin")
    parser.add_argument("--character", type=Path, default=CHARACTER)
    parser.add_argument(
        "--seed", type=int, help="Use the transcript's character seed or 60704 by default"
    )
    parser.add_argument("--config", type=Path, help="JSON object overriding Config defaults")
    parser.add_argument(
        "--show-config", action="store_true", help="Print resolved settings and exit"
    )
    parser.add_argument(
        "--keywords-only", action="store_true", help="Disable embeddings for a diagnostic run"
    )
    parser.add_argument(
        "--transcript", type=Path, help="Replay a JSON messages record and measure uptake"
    )
    parser.add_argument("--json", action="store_true", help="Write full traces as JSON lines")
    args = parser.parse_args()
    if args.messages and args.transcript:
        parser.error("Supply partner messages or --transcript")
    try:
        config = Config.load(args.config, keywords_only=args.keywords_only)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.show_config:
        print(json.dumps(asdict(config), indent=2))
        return
    transcript = json.loads(args.transcript.read_text()) if args.transcript else None
    seed = args.seed
    if seed is None:
        seed = (transcript or {}).get("case", {}).get("character_seed", 60704)
    sim = CharacterSimulator(args.character, config)
    state = sim.initialize(seed)
    if args.json:
        print(json.dumps({"config": asdict(config), "initial_state": asdict(state)}))
    for message, reply in exchanges(args, transcript):
        turn = sim.step(state, message)
        state = turn.state
        uptake = sim.uptake(turn, reply) if reply is not None else None
        if args.json:
            print(json.dumps(dict(asdict(turn), uptake=uptake)), flush=True)
            continue
        print(f"\nTurn {state.turn}    {message}")
        print(
            f"Valence {state.valence:+.2f}    Arousal {state.arousal:+.2f}    "
            f"Words {turn.base_words} → {turn.target_words}"
        )
        print("Hot   ", " ".join(f"{n}={state.activation[n]:.2f}" for n in turn.hot))
        for walk in turn.walks:
            print("Walk  ", " → ".join(walk))
        if uptake is not None:
            print("Uptake", ", ".join(uptake))
        print("\n" + turn.system_prompt, flush=True)


if __name__ == "__main__":
    main()
