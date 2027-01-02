"""Run a single web-enabled One evaluation with the free Inkling teacher."""

import argparse
import fcntl
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from dramatist.common.codex import SOL
from dramatist.common.records import save
from dramatist.rl.inkling import MODEL, _Renderer
from dramatist.simulation.browsing import BrowserGym
from dramatist.simulation.episodic import Subconscious
from dramatist.simulation.experience import CONTEXT, RESERVE, Window, compact
from dramatist.simulation.exploration import Decision, snapshots

from .collect import Requests
from .filter import read_json, repetitions
from .journal import Life, create_journal, instructions, load_codec, manifest, sha
from .run import DEFAULT_STEPS, PROFILE

PREFIX = '{"thought":"'


def messages(transcript, reminder):
    return [
        {"role": "system", "content": instructions(True)},
        {"role": "user", "content": transcript + reminder},
    ]


def plan_for(index, reminder):
    plan = manifest(60704, "qualification", True, 300000)
    return dict(
        plan,
        roots=[plan["roots"][index - 1]],
        model=MODEL,
        effort=0.0,
        prefix=PREFIX,
        temperature=0.8,
        steps=DEFAULT_STEPS,
        max_tokens=RESERVE,
        search_provider=SOL,
        reminder_sha256=sha(reminder),
    )


def teacher_window(life, db, reminder):
    """Replay the actual teacher inputs, including early native context boundaries."""
    attempts = {}
    boundaries = set()
    for step, kind, data in db.execute(
        "SELECT step,kind,data FROM log WHERE branch=? ORDER BY rowid", (life.branch,)
    ):
        if kind == "rollover":
            boundaries.add(step)
        elif kind.startswith("teacher-") and not kind.endswith("_pending"):
            attempts.setdefault(step, []).append(json.loads(data))
    window = Window(life.window.codec)
    for step, past in enumerate(snapshots(life.trace), 1):
        window.prepare(past, force_rollover=step in boundaries)
        if step <= len(life.keys):
            digest = sha(compact(messages(window.request(), reminder)))
            answers = attempts.get(step, [])
            if not answers or any(a["request"] != digest for a in answers):
                raise ValueError(f"Teacher input changed at step {step}")
            decision = life.trace.events[step - 1].decision
            if Decision.parse(answers[-1]["response"]["text"]) != decision:
                raise ValueError(f"Teacher response changed at step {step}")
            window.commit(decision, life.keys[step - 1])
    return window


@dataclass
class Teacher:
    render: _Renderer
    client: object
    window: Window
    reminder: str

    def decide(self, request, retry_invalid):
        import tinker

        render, window = self.render, self.window

        def encode():
            chat = messages(window.request(), self.reminder)
            if sha(chat[0]["content"]) != request.plan["prompt_sha256"]:
                raise ValueError("Teacher instructions changed")
            return compact(chat), render.encode(chat, PREFIX)

        prompt, ids = encode()
        if len(ids) + RESERVE > CONTEXT:
            before = len(ids)
            window.pending = None
            window.prepare(request.life.trace, force_rollover=True)
            prompt, ids = encode()
            if len(ids) + RESERVE > CONTEXT:
                raise ValueError("Inkling input exceeds context even after rollover")
            request.record("rollover", before=before, after=len(ids))

        def sample(attempt):
            seed = request.life.root["seed"] + 100 * request.life.step + attempt
            params = tinker.types.SamplingParams(
                max_tokens=RESERVE,
                seed=seed,
                temperature=request.plan["temperature"],
                stop=render.stop,
            )
            response = self.client.sample(
                prompt=tinker.types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params
            ).result()
            seq = response.sequences[0]
            usage = {
                "input_tokens": len(ids),
                "output_tokens": len(seq.tokens),
                "stop": seq.stop_reason,
            }
            if seq.stop_reason != "stop":
                return "", dict(usage, incomplete=render.tok.decode(seq.tokens))
            return PREFIX + render.decode(seq), usage

        return request.sample_decision(prompt, sample, retry_invalid)


def evaluate(folder, db, plan, reminder, retry_invalid):
    codec = load_codec()
    life = Life.restore(db, plan["roots"][0], codec)
    if life.step <= plan["steps"]:
        import tinker

        render = _Renderer()
        service = tinker.ServiceClient()
        client = service.create_sampling_client(base_model=MODEL).result()
        mind = Subconscious(life.trace.settings)
        window = teacher_window(life, db, reminder)
        teacher = Teacher(render, client, window, reminder)
        browser = None

        def visit(url):
            nonlocal browser
            if browser is None:
                browser = BrowserGym(codec.tokenizer)
            return browser.visit(url)

        try:
            while life.step <= plan["steps"]:
                request = Requests(folder, db, life, plan)
                request.step(mind, visit, retry_invalid=retry_invalid, teacher=teacher)
                event = life.trace.events[-1]
                window.commit(event.decision, life.keys[-1])
                window.prepare(life.trace)
                print(len(life.keys), event.decision.model_dump_json(), flush=True)
        finally:
            if browser:
                browser.close()
    replay = Life.restore(db, life.root, codec)
    if replay.trace != life.trace or replay.keys != life.keys:
        raise ValueError("Inkling evaluation replay mismatch")
    teacher_window(replay, db, reminder)
    save(folder / "trace.json", life.trace.model_dump(mode="json", exclude_none=True))
    flags = {i: f for i, f in enumerate(repetitions(life.trace), 1) if f}
    save(folder / "flags.json", flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--life", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--baseline", action="store_true", help="Use the original Light prompt")
    parser.add_argument("--retry-invalid", action="store_true")
    args = parser.parse_args()
    reminder = "" if args.baseline else "\n\n" + (PROFILE / "inkling.md").read_text().strip()
    plan = plan_for(args.life, reminder)
    folder = args.folder
    if not folder.exists():
        create_journal(folder, plan)
        save(folder / "prompt.json", messages("", reminder))
    with (
        (folder / "manifest.json").open() as lock,
        closing(
            sqlite3.connect((folder / "journal.db").resolve().as_uri() + "?mode=rw", uri=True)
        ) as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read_json(folder / "manifest.json") != plan or db.execute(
            "SELECT hash FROM plan"
        ).fetchone() != (sha(compact(plan)),):
            parser.error("Settings changed. Use a fresh evaluation directory.")
        evaluate(folder, db, plan, reminder, args.retry_invalid)


if __name__ == "__main__":
    main()
