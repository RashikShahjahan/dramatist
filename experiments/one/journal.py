"""Immutable population and append-only branches of One's private life journal."""

import hashlib
import json
import platform
import random
import sqlite3
from contextlib import closing
from importlib.metadata import version

from dramatist.common.codex import EFFORT, SOL
from dramatist.common.records import digest, save
from dramatist.simulation.character import Config
from dramatist.simulation.episodic import Memory
from dramatist.simulation.experience import (
    CONTEXT,
    OVERLAP,
    RECENT,
    RESERVE,
    VERSION,
    Codec,
    Window,
    compact,
)
from dramatist.simulation.exploration import Decision, Event, replay_event
from dramatist.simulation.reading import OVERLAP_TOKENS, PASSAGE_TOKENS, outcome
from dramatist.training.reference import BASE, ONE_TOKENIZER, REVISION, one_tokenizer

from .filter import FAILURE_LIMIT, OPENING_WORDS, SEARCH_LIMIT, SEARCH_WINDOW, read_json
from .generate import teacher_prompt
from .run import PROFILE, start

CHECKPOINT = 25


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_codec(path=None, *, offline=False):
    return Codec(one_tokenizer(path, offline=offline))


def instructions(web):
    text = "\n\n".join(
        (PROFILE / name).read_text().strip() for name in ("teacher.md", "core.md", "continuous.md")
    )
    return (
        teacher_prompt(text, web)
        + "\n\nExperience follows in ChatML. Complete only the final assistant turn.\n"
    )


def manifest(seed, population, web, teacher_input_bytes):
    rng = random.Random(seed)
    if population == "pilot":
        cohorts = [
            (split, depth)
            for depth, n in [(2, 3), (6, 2), (12, 1)]
            for split, m in [("train", 8), ("validation", 1), ("heldout", 1)]
            for _ in range(m * n)
        ]
    elif population == "qualification":
        cohorts = [("qualification", 2)] * 3
    else:
        raise ValueError("Unknown population")
    rng.shuffle(cohorts)
    seeds = rng.sample(range(2**32), len(cohorts))
    roots = [
        {
            "root": f"life-{i:03}",
            "seed": s,
            "split": split,
            "depth": depth,
            "parent": None,
            "fork": 0,
        }
        for i, ((split, depth), s) in enumerate(zip(cohorts, seeds, strict=True), 1)
    ]
    config = Config()
    return {
        "seed": seed,
        "population": population,
        "roots": roots,
        "web": web,
        "model": SOL,
        "effort": EFFORT,
        "teacher_input_bytes": teacher_input_bytes,
        "prompt_sha256": sha(instructions(web)),
        "settings_sha256": digest(PROFILE / "settings.json"),
        "tokenizer": BASE,
        "revision": REVISION,
        "tokenizer_sha256": ONE_TOKENIZER,
        "serializer": VERSION,
        "context": CONTEXT,
        "overlap": OVERLAP,
        "recent_tokens": RECENT,
        "passage_tokens": PASSAGE_TOKENS,
        "passage_overlap": OVERLAP_TOKENS,
        "reserve": RESERVE,
        "embedding": [config.model, config.revision, config.max_length],
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in ("numpy", "onnxruntime", "vaderSentiment", "tokenizers", "pydantic")
        },
        "filter": {
            "version": 1,
            "opening_limit": 2,
            "words": OPENING_WORDS,
            "search": SEARCH_LIMIT,
            "distance": SEARCH_WINDOW,
            "failure": FAILURE_LIMIT,
        },
    }


def initialize(folder, **options):
    return create_journal(folder, manifest(**options))


def create_journal(folder, plan):
    folder.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(folder / "journal.db")) as db, db:
        db.executescript("""
        CREATE TABLE plan(hash TEXT);
        CREATE TABLE branches(id INTEGER PRIMARY KEY, root TEXT, parent INTEGER, fork INTEGER);
        CREATE TABLE steps(branch INTEGER, step INTEGER, key TEXT UNIQUE, data TEXT,
            checkpoint TEXT, closed TEXT, PRIMARY KEY(branch,step));
        CREATE TABLE log(branch INTEGER, step INTEGER, kind TEXT, data TEXT);
        CREATE INDEX requests ON log(branch,step);
        CREATE TABLE reviews(key TEXT PRIMARY KEY, verdict TEXT);
        """)
        db.execute("INSERT INTO plan VALUES (?)", (sha(compact(plan)),))
        db.executemany(
            "INSERT INTO branches(root,fork) VALUES (?,0)", [(r["root"],) for r in plan["roots"]]
        )
    save(folder / "manifest.json", plan)
    return plan


def verify(folder, db):
    plan = read_json(folder / "manifest.json")
    expected = manifest(
        **{k: plan[k] for k in ("seed", "population", "web", "teacher_input_bytes")}
    )
    if plan != expected or db.execute("SELECT hash FROM plan").fetchone() != (sha(compact(plan)),):
        raise ValueError("Manifest or generation settings changed")
    return plan


def lineage(db, root):
    branches = db.execute(
        "SELECT id,parent,fork FROM branches WHERE root=? ORDER BY id", (root,)
    ).fetchall()
    if not branches:
        raise ValueError("Missing root")
    previous = None
    rows = []
    for branch, parent, fork in branches:
        if parent != previous or not 0 <= fork <= len(rows):
            raise ValueError("Invalid fork")
        del rows[fork:]
        rows.extend(
            db.execute("SELECT branch,step,key FROM steps WHERE branch=? ORDER BY step", (branch,))
        )
        previous = branch
    return previous, rows


def checkpoint(trace):
    return compact(
        {
            "graph": trace.graph.model_dump(mode="json"),
            "history": trace.history,
            "failures": trace.failures,
        }
    )


class Life:
    def __init__(self, root, codec):
        self.root = root
        self.trace = start(root["seed"])
        self.keys = []
        self.signature = hashlib.sha256()
        self.window = Window(codec)
        self.window.prepare(self.trace)

    @property
    def step(self):
        return len(self.keys) + 1

    def advance(self, trace, branch):
        event = trace.events[-1]
        # Fingerprint the supplied view, decision and result, independent of hidden IDs.
        self.signature.update(
            compact(
                [
                    self.window.pending[0],
                    event.decision.model_dump(mode="json"),
                    outcome(event.result),
                ]
            ).encode()
        )
        data = compact(
            {
                "previous": self.keys[-1] if self.keys else None,
                "input": sha(self.window.request()),
                "event": event.model_dump(mode="json"),
                "created": [
                    n.model_dump(mode="json")
                    for n in trace.graph.nodes[len(self.trace.graph.nodes) :]
                ],
                "history": trace.history,
                "failures": trace.failures,
            }
        )
        key = sha(compact([self.root, branch, self.step, sha(data)]))
        self.window.commit(event.decision, key)
        closed = self.window.prepare(trace)
        saved = checkpoint(trace) if closed or self.step % CHECKPOINT == 0 else None
        self.keys.append(key)
        self.trace = trace
        return key, data, saved, compact(closed) if closed else None

    def commit(self, db, trace):
        with db:
            db.execute(
                "INSERT INTO steps VALUES (?,?,?,?,?,?)",
                (self.branch, self.step, *self.advance(trace, self.branch)),
            )

    @classmethod
    def restore(cls, db, root, codec, *, on_window=None):
        life = cls(root, codec)
        life.branch, rows = lineage(db, root["root"])
        for branch, step, key in rows:
            if step != life.step:
                raise ValueError("Missing journal step")
            data, saved, closed = db.execute(
                "SELECT data,checkpoint,closed FROM steps WHERE key=?", (key,)
            ).fetchone()
            record = json.loads(data)
            event = Event.model_validate(record["event"])
            Decision.model_validate(record["event"]["decision"])
            past = life.trace
            failures = past.failures.copy()
            nodes = past.graph.nodes + tuple(Memory.model_validate(n) for n in record["created"])
            trace = replay_event(past, event, nodes, failures).model_copy(
                update={"failures": failures}
            )
            if life.advance(trace, branch) != (key, data, saved, closed):
                raise ValueError(f"Journal replay mismatch at step {step}")
            if closed and on_window:
                on_window(json.loads(closed), life)
        return life
