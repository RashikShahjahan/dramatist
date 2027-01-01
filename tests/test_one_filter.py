import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.common.records import save
from dramatist.simulation.browsing import Failure, Page
from dramatist.simulation.exploration import Decision, Trace
from experiments.one import review
from experiments.one.filter import screen
from tests.test_one import PAGES, SEARCH, VISIT, A, B, act, simulator
from tests.test_one_review import answer


class TestOneFilter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "filtered"
        self.reviews = self.root / "reviews"
        self.verdicts = self.root / "verdicts.json"

    def write(self, trace, name="source.json"):
        path = self.root / name
        path.write_text(trace.model_dump_json(exclude_none=True))
        return path

    def queue(self):
        return [json.loads(line) for line in (self.out / "queue.jsonl").read_text().splitlines()]

    def prefix(self, output, index=1):
        path = output / f"trace-{index:03d}" / "trace.json"
        trace = Trace.model_validate_json(path.read_text())
        list(review.decisions(trace))
        return trace

    def rate(self, path, ratings, first=1):
        with (
            patch("sys.stdout", io.StringIO()),
            patch.object(
                review,
                "evaluate",
                side_effect=[review.Review(**(answer() | change)) for change in ratings],
            ),
        ):
            review.run([path], self.reviews, first, 1)

    def test_reject_bad_archives_without_affecting_other_traces(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        valid = self.write(session.trace)
        paths = [valid]
        for i, kind in enumerate(["missing", "link", "recall", "edge", "conflict", "history"]):
            data = json.loads(valid.read_text())
            event = data["events"][0]
            if kind == "missing":
                del event["decision"]["thought"]
            if kind == "link":
                event["decision"]["action"] = VISIT
            if kind == "recall":
                event["recalled"] = [2]
            if kind == "edge":
                data["graph"]["nodes"][0]["links"] = {"1": 0.5}
            if kind == "conflict":
                event["changes"][0]["conflicts"] = [1]
            if kind == "history":
                data["history"] = []
            path = self.root / f"{i}.json"
            save(path, data)
            paths.append(path)
        malformed = self.root / "malformed.json"
        malformed.write_text("{")
        duplicate = self.root / "fields.json"
        duplicate.write_text(valid.read_text().replace('"thought":', '"thought":"x","thought":', 1))
        report = screen([*paths, malformed, duplicate], self.out)
        self.assertEqual(report["counts"]["invalid_traces"], 8)
        self.assertEqual(report["counts"]["candidate"], 1)
        self.assertEqual(self.prefix(self.out), session.trace)
        self.assertTrue(all("error" in row for row in report["traces"][1:]))

    def test_cut_before_repeated_search_and_restore_exact_checkpoint(self):
        session = simulator(
            visit=Mock(side_effect=[Page(url=A, text="Same"), Page(url=B, text="Same")])
        )
        act(session, SEARCH, "Maybe this.")
        before = session.trace
        act(session, {"op": "search", "query": " RED   & BLUE? #1 "}, "Look again.")
        session.step(Decision(thought="A different idea."))
        path = self.write(session.trace)
        saved = path.read_bytes()
        report = screen([path], self.out)
        self.assertEqual(report["counts"]["held"], 2)
        self.assertEqual(self.prefix(self.out), before)
        self.assertEqual(session.trace.graph.nodes[1].sources, (A, B))
        (item,) = self.queue()
        self.assertEqual(item["state"], before.visible())
        self.assertEqual(item["reasons"], ["repeated_search"])
        self.assertNotIn(B, json.dumps(item))
        save(self.verdicts, {item["id"]: "keep"})
        kept = self.root / "kept"
        screen([path], kept, verdicts=self.verdicts)
        self.assertEqual(self.prefix(kept), session.trace)
        self.assertEqual(path.read_bytes(), saved)

    def test_quiet_failure_and_alternating_search_loop(self):
        session = simulator(visit=lambda url: Failure(url=url, error="Unavailable"))
        act(session, SEARCH, "Anything here?")
        session.step(Decision(thought="Maybe later."))
        act(session, {"op": "search", "query": "other"}, "Something else.")
        act(session, SEARCH, "Try that first one.")
        session.step(Decision(thought="  MAYBE later."))
        report = screen([self.write(session.trace)], self.out)
        self.assertEqual(report["counts"]["candidate"], 3)
        self.assertEqual(report["flags"], {"repeated_search": 1, "repeated_thought": 1})
        self.assertEqual([item["step"] for item in self.queue()], [4, 5])

    def test_cached_results_are_not_a_new_search(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH, "Look for something.")
        act(session, VISIT, "What is on this page?")
        act(session, {"op": "visit", "id": 2}, "What was the first result?")
        report = screen([self.write(session.trace)], self.out)
        self.assertEqual(report["counts"]["candidate"], 3)
        self.assertEqual(report["flags"], {})
        self.assertEqual(self.prefix(self.out), session.trace)

    def test_unique_trajectories_and_generated_openings_only(self):
        paths = []
        for i, thought in enumerate(
            [
                "Where is the end?",
                "Where is the end?",
                "Where is the start?",
                "Where is the middle?",
            ]
        ):
            session = simulator()
            session.step(Decision(thought="Supplied seed."))
            session.step(Decision(thought=thought))
            trace = session.trace.model_copy(update={"seed": i})
            paths.append(self.write(trace, f"{i}.json"))
        report = screen(paths, self.out, first=2)
        self.assertEqual(report["counts"]["duplicate_traces"], 1)
        self.assertEqual(report["traces"][1]["duplicate_of"], "trace-001")
        self.assertEqual(report["counts"]["candidate"], 2)
        (item,) = self.queue()
        self.assertEqual(item["trace"], "trace-004")
        self.assertEqual(item["step"], 2)
        self.assertEqual(item["reasons"], ["overused_opening"])
        self.assertFalse((self.out / "trace-004").exists())
        self.assertEqual(len(self.prefix(self.out).events), 2)

    def test_different_observations_survive(self):
        paths = []
        for i, page in enumerate(PAGES):
            session = simulator(visit=Mock(return_value=page))
            act(session, SEARCH)
            paths.append(self.write(session.trace, f"{i}.json"))
        report = screen(paths, self.out)
        self.assertEqual(report["counts"]["candidate_traces"], 2)

    def test_astra_triage_manual_verdicts_and_suffix(self):
        session = simulator()
        for thought in ["Seed", "First", "Second", "Third", "Fourth"]:
            session.step(Decision(thought=thought))
        path = self.write(session.trace)
        self.rate(path, [{}, {"issue": "knowledge"}, {"grounding": 3}, {}], first=2)
        save(self.reviews / "flags.json", {"flags": []})
        with patch.object(review, "evaluate", side_effect=AssertionError):
            report = screen([], self.out, reviews=self.reviews)
        self.assertEqual(report["first"], 2)
        self.assertEqual(report["counts"]["candidate"], 1)
        self.assertEqual(report["counts"]["held"], 3)
        a, b = self.queue()
        self.assertEqual(a["review"]["issue"], "knowledge")
        self.assertEqual(b["reasons"], ["astra_score"])
        save(self.verdicts, {a["id"]: "reject", b["id"]: "keep"})
        out = self.root / "cut"
        report = screen([], out, reviews=self.reviews, verdicts=self.verdicts)
        self.assertEqual(report["counts"]["discarded"], 3)
        self.assertEqual(report["counts"]["queued"], 0)
        self.assertEqual(len(self.prefix(out).events), 2)
        with self.assertRaisesRegex(ValueError, "stale"):
            screen([path], self.root / "stale", first=2, verdicts=self.verdicts)
        self.assertFalse((self.root / "stale").exists())

    def test_fail_closed_on_missing_stale_or_changed_reviews(self):
        session = simulator()
        session.step(Decision(thought="A"))
        session.step(Decision(thought="B"))
        path = self.write(session.trace)
        self.rate(path, [{}, {}])
        file = self.reviews / "trace-001/002.json"
        data = json.loads(file.read_text())
        with self.assertRaises(ValueError):
            screen([], self.out, reviews=self.reviews, first=2)
        file.unlink()
        with self.assertRaises(FileNotFoundError):
            screen([], self.out, reviews=self.reviews)
        save(file, data | {"prompt_hash": "changed"})
        with self.assertRaisesRegex(ValueError, "Changed review input"):
            screen([], self.out, reviews=self.reviews)
        save(file, data)
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Trace changed"):
            screen([], self.out, reviews=self.reviews)
        self.assertFalse(self.out.exists())
