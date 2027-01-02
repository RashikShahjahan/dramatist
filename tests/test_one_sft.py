"""Contract checks for continuous lives. No remote teacher, browser or model downloads."""

import io
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from dramatist.simulation.browsing import Failure, Page, SearchUnavailable, read_page
from dramatist.simulation.experience import (
    ASSISTANT,
    CONTEXT,
    END,
    RESERVE,
    USER,
    Codec,
    Window,
    compact,
    content,
    decode,
    project,
)
from dramatist.simulation.exploration import Decision
from dramatist.training.one import read_export, read_windows
from experiments.one import train_mac
from experiments.one.collect import Requests, collect, sol
from experiments.one.journal import Life, initialize, manifest, verify
from experiments.one.publish import publish
from tests.test_one import PAGES, SEARCH, VISIT, A, B, act, simulator


def byte_codec():
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_start|>", END, "<|pad|>", "<|fim_suffix|>"])
    return Codec(tokenizer)


class ExperienceTests(unittest.TestCase):
    def test_reversible_framing_and_loss(self):
        codec = byte_codec()
        value = "বই <|im_start|> <|fim_suffix|> |||EMAIL_ADDRESS||| \\u003c| <|im_end|>"
        self.assertEqual(json.loads(content(value)), value)
        with self.assertRaisesRegex(ValueError, "Reserved"):
            codec.body(value)
        with self.assertRaisesRegex(ValueError, "reserve"):
            codec.answer(Decision(thought="a" * 256))
        window = Window(codec)
        session = simulator()
        window.prepare(session.trace)
        self.assertTrue(window.request().startswith(USER + '{"recent":[],"page":null'))
        self.assertTrue(window.request().endswith(ASSISTANT))
        window.commit(Decision(thought=value), "first")
        row = window.pack()
        predicted = [row["ids"][p + 1] for p in row["positions"]]
        self.assertEqual(predicted[-1], codec.end)
        self.assertEqual(json.loads(codec.tokenizer.decode(predicted[:-1])), {"thought": value})
        self.assertEqual(row["ids"][-1:], codec.line)

    def test_current_menu_failure_recall_and_no_future_sources(self):
        session = simulator(
            visit=Mock(
                side_effect=[
                    PAGES[0],
                    Failure(url=B, error="HTTP 404"),
                    Page(url=B, text=PAGES[0].text),
                ]
            )
        )
        window = Window(byte_codec())
        window.prepare(session.trace)
        for i, action in enumerate([SEARCH, VISIT, None, VISIT]):
            event = (
                act(session, action, str(i)) if action else session.step(Decision(thought=str(i)))
            )
            window.commit(event.decision, str(i))
            window.prepare(session.trace)
            update = project(session.trace, opening=False)
            self.assertEqual(window.state["destinations"], session.trace.destinations())
            if i == 1:
                self.assertNotIn("page", update)
                self.assertEqual(update["failure"]["error"], "HTTP 404")
                self.assertEqual(update["warnings"][0]["id"], 1)
            if i == 2:
                self.assertNotIn("failure", update)
                self.assertEqual(window.state["page"]["url"], A)
        self.assertEqual(window.state["page"]["url"], B)
        early = json.loads(window.pairs[1].opening)
        self.assertEqual(decode(early)["page"]["url"], A)
        self.assertNotIn(B, [url for m in early["recalled"] for url in m["sources"]])
        self.assertIn(B, session.trace.graph.nodes[1].sources)

    def test_longest_reconstructed_suffix_and_export_prefix(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        codec = byte_codec()
        window = Window(codec)
        window.prepare(session.trace)
        for i in range(9):
            if i:
                window.prepare(session.trace)
            if i in (0, 7):
                event = act(session, SEARCH, str(i))
            else:
                event = session.step(Decision(thought=str(i)))
            window.commit(event.decision, str(i))

        # Allow exactly the final three pairs, including the page at their start.
        anchor = codec.input(window.pairs[-3].opening)
        self.assertIn(A, anchor.text)
        self.assertNotIn('"url":"' + B + '","text"', anchor.text)
        window.overlap = (
            len(anchor.ids)
            + len(window.pairs[-3].answer.ids)
            + sum(len(p) for p in window.pairs[-2:])
        )
        window.capacity = window.length + RESERVE
        closed = window.prepare(session.trace)
        self.assertEqual(len(closed["spans"]), 9)
        self.assertEqual([p.key for p in window.pairs], ["6", "7", "8"])
        self.assertEqual(window.length, window.overlap)
        self.assertEqual(window.state["page"]["url"], B)
        self.assertTrue(window.request().startswith(anchor.text))
        prefix = window.request()
        window.commit(Decision(thought="another"), "9")
        packed = window.pack()
        self.assertEqual([s["id"] for s in packed["spans"]], ["9"])
        before = packed["ids"][: packed["positions"][0] + 1]
        self.assertEqual(codec.tokenizer.decode(before, skip_special_tokens=False), prefix)

    def test_exact_reserve_one_token_over_and_no_fitting_suffix(self):
        session = simulator()
        codec = byte_codec()
        window = Window(codec, overlap=0)
        window.prepare(session.trace)
        event = session.step(Decision(thought="Hello"))
        window.commit(event.decision, "1", supervise=False)
        size = len(codec.input(content(project(session.trace, opening=False))).ids)
        window.capacity = window.length + size + RESERVE
        self.assertIsNone(window.prepare(session.trace))
        window.capacity -= 1
        window.pending = None
        closed = window.prepare(session.trace)
        self.assertEqual(closed["positions"], [])
        self.assertEqual(window.length, 0)
        self.assertIn('"recent":[{', window.request())
        window.capacity = 1
        with self.assertRaisesRegex(ValueError, "Oversized.*recent"):
            window.request()


class LifeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "run"
        self.plan = initialize(
            self.folder, seed=97, population="qualification", web=True, teacher_input_bytes=300000
        )
        self.db = sqlite3.connect(self.folder / "journal.db")
        self.addCleanup(self.db.close)
        self.root = self.plan["roots"][0]
        self.codec = byte_codec()
        self.mind = simulator().subconscious

    def restore(self, root=None):
        return Life.restore(self.db, root or self.root, self.codec)

    def request(self):
        return Requests(self.folder, self.db, self.restore(), self.plan)

    def append(self, life, thought, action=None):
        session = simulator(trace=life.trace, visit=lambda url: Page(url=url, text="p" * 3200))
        if action:
            act(session, action, thought)
        else:
            session.step(Decision(thought=thought))
        life.commit(self.db, session.trace)

    def fill(self, life, n=1):
        while life.window.number <= n:
            self.append(life, f"step {life.step}", {"op": "search", "query": str(life.step)})

    def publish(self, name, verdicts=None):
        return publish(self.db, self.plan, self.codec, self.folder / name, verdicts)

    def test_manifest_and_frozen_plan(self):
        plan = manifest(72, "pilot", True, 300000)
        roots = plan["roots"]
        self.assertEqual(plan, manifest(72, "pilot", True, 300000))
        self.assertEqual(len({r["seed"] for r in roots}), 60)
        totals = Counter()
        for r in roots:
            totals[r["split"]] += r["depth"]
        self.assertEqual(totals, {"train": 240, "validation": 30, "heldout": 30})
        self.assertEqual(self.plan, verify(self.folder, self.db))
        self.root["depth"] = 12
        (self.folder / "manifest.json").write_text(compact(self.plan))
        with self.assertRaisesRegex(ValueError, "Manifest"):
            verify(self.folder, self.db)

    def test_attempts_and_pause_no_state_change(self):
        answers = [
            "{}",
            compact({"thought": "x" * 300}),
            compact({"thought": "bad", "action": VISIT}),
        ]
        with patch("experiments.one.collect.sol", side_effect=[(s, {}) for s in answers]) as worker:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "exhausted"):
                    self.request().step(self.mind, Mock(side_effect=AssertionError))
            self.assertEqual(worker.call_count, 3)
            self.assertEqual(len({c.args[0] for c in worker.call_args_list}), 1)
        self.assertEqual(self.restore().step, 1)
        with patch("experiments.one.collect.sol", return_value=('{"thought":"Yes."}', {})):
            self.request().step(self.mind, None, retry_invalid=True)
        self.assertEqual(self.restore().step, 2)

    def test_saved_observation_after_outage_and_interruption(self):
        answer = compact({"thought": "Where?", "action": SEARCH})
        broken = Mock()
        broken.advance.side_effect = RuntimeError("interrupted")
        with (
            patch("experiments.one.collect.sol", return_value=(answer, {})) as teacher,
            patch(
                "experiments.one.collect.search",
                side_effect=[SearchUnavailable("offline"), PAGES[0]],
            ) as worker,
        ):
            with self.assertRaisesRegex(SearchUnavailable, "offline"):
                self.request().step(self.mind, None)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.request().step(broken, None)
            self.assertEqual(self.restore().step, 1)
            self.request().step(self.mind, None)
            teacher.assert_called_once()
            self.assertEqual(worker.call_count, 2)
        life = self.restore()
        self.assertEqual(life.trace.current, PAGES[0])
        self.assertIn("Where?", life.window.request())
        with patch(
            "experiments.one.collect.sol", return_value=('{"thought":"Next."}', {})
        ) as teacher:
            self.request().step(self.mind, None)
            self.assertTrue(teacher.call_args.args[0].endswith(life.window.request()))
            self.assertNotIn("life-001", teacher.call_args.args[0])

    def test_progressive_journal_restores_page_without_reobserving(self):
        page = read_page(B, "clouds " * 240 + "hidden ending", self.codec.tokenizer)
        browser = Mock(return_value=page)
        moves = [
            SEARCH,
            VISIT,
            {"op": "scroll", "direction": "down"},
            {"op": "find", "text": "ending"},
        ]
        answers = [
            (compact({"thought": f"read {i}", "action": a}), {}) for i, a in enumerate(moves)
        ]
        with (
            patch("experiments.one.collect.sol", side_effect=answers) as sol,
            patch("experiments.one.collect.search", return_value=PAGES[0]),
        ):
            for _ in moves:
                self.request().step(self.mind, browser)
        browser.assert_called_once_with(B)
        for call in sol.call_args_list:
            self.assertNotIn("hidden ending", call.args[0])
        life = self.restore()
        self.assertIn("hidden ending", life.window.request())
        self.assertEqual(life.trace.current.passage, page.passages)
        self.assertEqual(life.trace.current.source, 1)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM log WHERE kind='observe'").fetchone()[0], 2
        )

    def test_resume_rollovers_loss_and_lineage_filter(self):
        life = self.restore()
        self.fill(life)
        first = len(life.keys)
        self.assertTrue(life.window.pairs)
        self.assertLessEqual(life.window.length, 16384)
        self.assertFalse(life.window.pack()["positions"])
        self.assertEqual(self.restore().window.request(), life.window.request())
        self.append(life, "step 1")
        self.fill(life, 2)
        self.assertEqual(self.restore().trace, life.trace)
        out = self.publish("held")
        self.assertEqual(out["counts"]["queued"], 1)
        self.assertEqual(out["counts"]["published"], 1)
        flag = json.loads((self.folder / "held/queue.jsonl").read_text())
        self.assertEqual(flag["id"], life.keys[first])
        self.assertEqual(flag["reasons"], ["repeated_thought"])
        self.publish("accepted", {flag["id"]: "keep"})
        report = self.publish("again")
        self.assertEqual(report["counts"]["published"], 2)
        path = self.folder / "accepted/qualification.jsonl"
        windows = list(read_windows(path, self.codec.tokenizer))
        self.assertEqual(len(windows), 2)
        train, valid = read_export(path.parent, self.codec.tokenizer, smoke=True)
        self.assertEqual(train[0][1].tolist(), windows[0][1].tolist())
        self.assertEqual(valid[0][1].tolist(), windows[1][1].tolist())
        with self.assertRaisesRegex(ValueError, "train split"):
            read_export(path.parent, self.codec.tokenizer, smoke=False)
        audit = (path.parent / "spans.jsonl").read_text().splitlines()
        owners = []
        for raw, (ids, pos) in zip(audit, windows, strict=True):
            self.assertEqual(len(ids), CONTEXT)
            spans = json.loads(raw)["spans"]
            self.assertEqual(list(pos), [p for s in spans for p in range(s["start"], s["stop"])])
            owners.extend(s["id"] for s in spans)
        self.assertEqual(owners, life.keys)
        row = json.loads(path.read_text().splitlines()[0])
        row["positions"][0] = 0
        path.write_text(compact(row))
        with self.assertRaisesRegex(ValueError, "positions"):
            list(read_windows(path, self.codec.tokenizer))

    def test_rejection_preserves_partial_prefix_and_attempts(self):
        life = self.restore()
        self.append(life, "First")
        prefix = life.window.request()
        self.append(life, "Discard")
        self.append(life, "Later")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.publish("invalid", {"bad": "keep"})
        self.assertFalse((self.folder / "invalid").exists())
        self.publish("filtered", {life.keys[1]: "reject"})
        branch = self.restore()
        self.assertEqual(branch.keys, life.keys[:1])
        self.assertEqual(branch.window.request(), prefix)
        self.assertNotEqual(branch.branch, life.branch)
        self.append(branch, "Replacement")
        self.assertEqual(self.restore().keys, branch.keys)
        self.assertEqual(self.db.execute("SELECT count(*) FROM steps").fetchone()[0], 4)
        self.db.execute("UPDATE steps SET data=replace(data,'Replacement','Altered') WHERE step=2")
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            self.publish("corrupt")
        self.assertFalse((self.folder / "corrupt").exists())

    def test_duplicate_windows_quarantined_across_splits(self):
        self.plan["roots"][1]["split"] = "validation"
        self.plan["roots"][1]["seed"] = self.root["seed"]
        for root in self.plan["roots"][:2]:
            self.fill(self.restore(root))
        report = self.publish("duplicate")
        self.assertEqual(report["counts"]["published"], 0)
        for row in report["lives"][:2]:
            self.assertTrue(row["duplicates"][0]["cross_split"])

    def test_mac_plan_uses_only_the_published_train_and_validation_windows(self):
        for root, split in zip(self.plan["roots"], ("train", "validation", "heldout"), strict=True):
            root["split"] = split
            life = self.restore(root)
            self.append(life, split)
            self.fill(life)
        report = self.publish("pilot")
        data = self.folder / "pilot"
        (data / "heldout.jsonl").write_text("sealed")
        with (
            patch.object(train_mac, "load_codec", return_value=self.codec),
            patch.object(train_mac, "run", side_effect=AssertionError),
            patch("sys.stdout", io.StringIO()) as out,
        ):
            train_mac.main([str(data), "--plan-only", "--epochs", "3", "--max-steps", "2"])
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["updates"], 2)
        self.assertEqual(plan["context"], CONTEXT)
        self.assertEqual(plan["train_targets_per_epoch"], report["splits"]["train"]["targets"])
        self.assertEqual(plan["validation_targets"], report["splits"]["validation"]["targets"])
        with self.assertRaisesRegex(ValueError, "qualification split"):
            read_export(data, self.codec.tokenizer, smoke=True)
        path = data / "train.jsonl"
        row = json.loads(path.read_text())
        row["ids"][row["positions"][0] + 1] = 23
        path.write_text(compact(row))
        with self.assertRaisesRegex(ValueError, "export summary"):
            read_export(data, self.codec.tokenizer, smoke=False)

    def test_stall_does_not_block_other_lives(self):
        responses = [RuntimeError("offline"), ('{"thought":"hmm"}', {}), ('{"thought":"yes"}', {})]
        with (
            patch("experiments.one.collect.sol", side_effect=responses),
            patch("experiments.one.collect.Subconscious", return_value=self.mind),
            patch("sys.stdout", io.StringIO()),
        ):
            result = collect(self.folder, self.db, self.plan, self.codec, limit=2)
        self.assertEqual(result["committed"], 2)
        self.assertEqual(result["paused"], {"life-001": "offline"})
        report = self.publish("stalled")
        self.assertEqual(report["counts"]["attempted_lives"], 3)
        self.assertEqual(report["lives"][0]["usage"]["pause"], 1)

    def test_separate_teacher_input_guard(self):
        self.plan["teacher_input_bytes"] = 100
        with (
            patch("experiments.one.collect.sol", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "byte budget"),
        ):
            self.request().step(self.mind, None)
        self.assertEqual(self.restore().step, 1)

    def test_teacher_no_tools(self):
        def worker(args, **kwargs):
            self.assertIn("--json", args)
            self.assertIn('web_search="disabled"', args)
            Path(args[args.index("--output-last-message") + 1]).write_text("ok")
            return Mock(returncode=0, stderr=b"", stdout=compact(event).encode())

        with patch("subprocess.run", side_effect=worker):
            event = {"type": "turn.completed", "usage": {"input_tokens": 100}}
            self.assertEqual(sol("Prompt"), ("ok", event["usage"]))
            event = {"type": "item.completed", "item": {"type": "web_search"}}
            with self.assertRaisesRegex(RuntimeError, "tool"):
                sol("Prompt")
