import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from dramatist.common.records import save
from dramatist.simulation.browsing import Failure, Page
from dramatist.simulation.exploration import Decision, Trace
from experiments.one.filter import screen
from experiments.one.replay import snapshots
from tests.test_one import PAGES, SEARCH, VISIT, A, B, C, act, simulator


class TestOneFilter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "filtered"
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
        list(snapshots(trace))
        return trace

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

    def test_late_return_then_persistent_search_in_branch(self):
        session = simulator(visit=lambda url: Page(url=url, text="Result"))
        for step in range(1, 12):
            if step in (1, 6, 11):
                act(session, SEARCH, f"Thought {step}")
            else:
                session.step(Decision(thought=f"Thought {step}"))
        path = self.write(session.trace)
        report = screen([path], self.out, first=6)
        self.assertEqual(report["counts"]["candidate"], 5)
        (item,) = self.queue()
        self.assertEqual(item["step"], 11)
        self.assertEqual(item["reasons"], ["repeated_search"])

    def test_search_window_includes_fourth_previous_decision(self):
        session = simulator(visit=lambda url: Page(url=url, text="Result"))
        act(session, SEARCH, "Try it.")
        for i in range(3):
            session.step(Decision(thought=f"Thought {i}"))
        act(session, SEARCH, "Once more.")
        report = screen([self.write(session.trace)], self.out)
        self.assertEqual(report["flags"], {"repeated_search": 1})
        self.assertEqual(self.queue()[0]["step"], 5)

    def test_persistent_failure_is_per_url_and_resets_on_change_or_success(self):
        failure = Failure(url=B, error="Unavailable")
        changed = Failure(url=B, error="Timeout")
        results = [
            failure,
            failure,
            Failure(url=C, error="Unavailable"),
            failure,
            changed,
            changed,
            changed,
            PAGES[1],
            changed,
            changed,
            changed,
            changed,
        ]
        session = simulator(visit=Mock(side_effect=results))
        for step in range(1, len(results) + 1):
            act(session, {"op": "search", "query": f"find {step}"}, f"Thought {step}")
        report = screen([self.write(session.trace)], self.out)
        self.assertEqual(report["flags"], {"repeated_failure": 1})
        self.assertEqual(self.queue()[0]["step"], len(results))
        self.assertEqual(len(self.prefix(self.out).events), len(results) - 1)

    def test_branch_retries_failed_link_after_quiet_steps(self):
        failure = Failure(url=B, error="Unsupported content type")
        session = simulator(visit=Mock(side_effect=[PAGES[0], *([failure] * 4)]))
        act(session, SEARCH, "Try a story.")
        for i in range(3):
            act(session, VISIT, f"Try this page {i}.")
            session.step(Decision(thought=f"Quiet thought {i}."))
        before = session.trace
        act(session, VISIT, "What follows that sentence?")
        path = self.write(session.trace)
        report = screen([path], self.out, first=7)
        self.assertEqual(report["counts"]["candidate"], 1)
        self.assertEqual(self.prefix(self.out), before)
        (item,) = self.queue()
        self.assertEqual(item["reasons"], ["repeated_failure"])
        self.assertEqual(item["state"], before.visible())
        save(self.verdicts, {item["id"]: "keep"})
        kept = self.root / "kept"
        screen([path], kept, first=7, verdicts=self.verdicts)
        self.assertEqual(self.prefix(kept), session.trace)

    def test_unique_trajectories_and_generated_openings_only(self):
        paths = []
        for i, thought in enumerate(
            [
                "Where is the end of this story?",
                "Where is the end of this story?",
                "Where is the end of this sentence?",
                "Wait, where is the end of this thought?",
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
        self.assertEqual(report["traces"][3]["overused_phrases"], ["where is the end of this"])
        self.assertFalse((self.out / "trace-004").exists())
        self.assertEqual(len(self.prefix(self.out).events), 2)

    def test_generic_starts_and_short_complete_openings(self):
        paths = []
        for i, thought in enumerate(
            [
                "I wonder what a door is.",
                "I wonder what it means.",
                "I wonder what I'd find.",
                "I'd like that.",
                "I’d like that!",
                "I'D LIKE THAT",
                "Go go go go go go go go.",
                "Go go go go go go again.",
            ]
        ):
            session = simulator()
            session.step(Decision(thought=thought))
            paths.append(self.write(session.trace, f"{i}.json"))
        report = screen(paths, self.out)
        self.assertEqual(report["flags"], {"overused_opening": 1})
        self.assertEqual(self.queue()[0]["trace"], "trace-006")
        strict = screen(paths, self.root / "strict", opening_limit=1)
        self.assertEqual(strict["flags"], {"overused_opening": 3})

    def test_different_observations_survive(self):
        paths = []
        for i, page in enumerate(PAGES):
            session = simulator(visit=Mock(return_value=page))
            act(session, SEARCH)
            paths.append(self.write(session.trace, f"{i}.json"))
        report = screen(paths, self.out)
        self.assertEqual(report["counts"]["candidate_traces"], 2)

    def test_reject_discards_suffix_even_with_later_keep(self):
        session = simulator()
        for thought in ["Seed", "First", "First", "Seed", "Fourth"]:
            session.step(Decision(thought=thought))
        path = self.write(session.trace)
        report = screen([path], self.out, first=2)
        self.assertEqual(report["first"], 2)
        self.assertEqual(report["counts"]["candidate"], 1)
        self.assertEqual(report["counts"]["held"], 3)
        a, b = self.queue()
        self.assertEqual([a["step"], b["step"]], [3, 4])
        self.assertEqual(a["reasons"], ["repeated_thought"])
        save(self.verdicts, {a["id"]: "reject", b["id"]: "keep"})
        out = self.root / "cut"
        report = screen([path], out, first=2, verdicts=self.verdicts)
        self.assertEqual(report["counts"]["discarded"], 3)
        self.assertEqual(report["counts"]["queued"], 0)
        self.assertEqual(len(self.prefix(out).events), 2)
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "stale"):
            screen([path], self.root / "stale", first=2, verdicts=self.verdicts)
        self.assertFalse((self.root / "stale").exists())
