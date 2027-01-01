import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.simulation.browsing import Failure, Page
from dramatist.simulation.exploration import Decision, Trace
from experiments.one import review
from tests.test_one import PAGES, SEARCH, VISIT, A, B, act, simulator


def answer():
    return {
        "character": 4,
        "grounding": 5,
        "continuity": 4,
        "emotion": 5,
        "private_speech": 5,
        "naturalness": 3,
        "issue": "none",
        "evidence": "The question follows the word it just read.",
    }


class TestDecisionReview(unittest.TestCase):
    def test_rebuild_exact_views_including_source_growth_cached_visit_and_failure(self):
        # Identical observations acquire another source. The second URL must not
        # appear in the earlier memory, even when reviewing the final trace.
        pages = [
            Page(url=A, text="The first report."),
            Page(url=B, text="The first report."),
            Failure(url=A, error="Access unavailable"),
            Page(url=A, text="Future observation"),
        ]
        session = simulator(visit=Mock(side_effect=pages))
        inputs = []
        for k, action in enumerate([SEARCH, SEARCH, VISIT, SEARCH, None, SEARCH, None]):
            inputs.append(session.trace.visible())
            if action:
                act(session, action, f"question {k}")
            else:
                session.step(Decision(thought=f"Quiet thought {k}", origin="invention"))
        archive = session.trace
        self.assertEqual(archive.graph.nodes[1].sources, (A, B))
        samples = list(review.decisions(archive))
        self.assertEqual([s for s, d in samples], inputs)
        self.assertEqual(
            next(m["sources"] for m in inputs[1]["recalled"] if m["origin"] == "observation"), [A]
        )
        self.assertNotIn(B, review.prompt(*samples[1]))
        self.assertNotIn("Future observation", review.prompt(*samples[5]))
        self.assertIn("Access unavailable", review.prompt(*samples[4]))
        self.assertEqual(inputs[4]["page"]["url"], A)
        for state, d in samples:
            body = json.loads(review.prompt(state, d).split("Decision JSON\n")[1])
            self.assertEqual(
                body, {"state": state, "decision": d.model_dump(mode="json", exclude_none=True)}
            )

    def test_replay_checks_cached_observation_and_recovers_v1_branch(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        act(session, VISIT)
        act(session, {"op": "visit", "id": 2})
        data = session.trace.model_dump(mode="json", exclude_none=True)
        data["events"][-1]["result"]["links"] = []
        with self.assertRaisesRegex(ValueError, "saved page"):
            list(review.snapshots(Trace.model_validate(data)))

        # A historical back action popped the history instead of appending a new visit.
        data = session.trace.model_dump(mode="json", exclude_none=True)
        data["version"] = 1
        data["events"][1]["decision"]["action"] = {"op": "open", "link": 1}
        data["events"][2]["decision"]["action"] = {"op": "back"}
        data["history"] = [0]
        archive = Trace.model_validate(data)
        old = list(review.decisions(archive))
        self.assertTrue(old[2][0]["can_back"])
        self.assertNotIn("destinations", old[2][0])
        branch = simulator(trace=archive, visit=Mock(side_effect=AssertionError))
        self.assertEqual(branch.trace.legacy_steps, 3)
        self.assertNotIn("can_back", branch.trace.visible())
        self.assertEqual(act(branch, VISIT).result, PAGES[1])
        resumed = Trace.model_validate_json(branch.trace.model_dump_json())
        samples = list(review.decisions(resumed))
        self.assertEqual(samples[:3], old)
        self.assertEqual(samples[3][0]["destinations"][0]["url"], B)
        self.assertEqual(samples[3][1].action.op, "visit")
        self.assertEqual(archive.version, 1)

    def test_illegal_links_bad_history_and_future_recall_fail(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        act(session, VISIT)
        trace = session.trace
        a, b = trace.events
        for bad in [
            trace.model_copy(update={"history": ()}),
            trace.model_copy(update={"events": (a.model_copy(update={"recalled": (3,)}), b)}),
            trace.model_copy(update={"events": (b, a)}),
            trace.model_copy(update={"events": (a.model_copy(update={"result": None}), b)}),
        ]:
            with self.subTest(bad=bad.history), self.assertRaises(ValueError):
                list(review.decisions(bad))

    def test_archive_suffix_cannot_influence_earlier_ratings(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        before = list(review.decisions(session.trace))
        act(session, VISIT)
        self.assertEqual(before, list(review.decisions(session.trace))[:1])
        self.assertEqual(set(before[0][0]), {"mood", "recalled", "recent"})

    def test_one_isolated_process_per_decision(self):
        def fake(cmd, **kwargs):
            self.assertIn("--ephemeral", cmd)
            self.assertIn("gpt-6.3-astra", cmd)
            self.assertIn("shell_tool", cmd)
            self.assertIn('web_search="disabled"', cmd)
            self.assertNotIn("private", cmd)
            self.assertEqual(kwargs["input"], b"private")
            f = Path(cmd[cmd.index("--output-last-message") + 1])
            self.assertEqual(f.parent, Path(kwargs["cwd"]))
            f.write_text(json.dumps(answer()))
            return Mock(returncode=0)

        with patch.object(review.subprocess, "run", side_effect=fake):
            self.assertEqual(review.evaluate("private").issue, "none")

    def test_resume_and_pin(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        act(session, VISIT)
        with tempfile.TemporaryDirectory() as tmp, patch("sys.stdout", io.StringIO()):
            root = Path(tmp)
            path = root / "saved.json"
            out = root / "reviews"
            path.write_text(session.trace.model_dump_json(exclude_none=True))
            with patch.object(review, "evaluate", return_value=review.Review(**answer())) as worker:
                review.run([path], out, 2, 2)
                review.run([path], out, 2, 2)
                self.assertEqual(worker.call_count, 1)
                self.assertFalse((out / "trace-001/001.json").exists())
                with self.assertRaises(ValueError):
                    review.run([path], out, 1, 2)
                file = out / "trace-001/002.json"
                data = json.loads(file.read_text())
                data["prompt_hash"] = "changed"
                file.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    review.run([path], out, 2, 2)
                path.write_text("changed")
                with self.assertRaises(ValueError):
                    review.run([path], out, 2, 2)
                self.assertEqual(worker.call_count, 1)

    def test_flagging_is_separate_from_style(self):
        for change in [
            {"grounding": 3},
            {"private_speech": 3},
            {"issue": "knowledge"},
            {"issue": "uncertain"},
        ]:
            self.assertTrue(review.Review(**(answer() | change)).needs_review)
        self.assertFalse(review.Review(**answer()).needs_review)

    def test_only_completed_reviews_publish_flags(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        act(session, VISIT)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sys.stdout", io.StringIO()),
            patch.object(review.time, "sleep"),
        ):
            root = Path(tmp)
            source, out = root / "source.json", root / "checks"
            source.write_text(session.trace.model_dump_json(exclude_none=True))
            good = review.Review(**answer())
            alert = review.Review(**(answer() | {"issue": "uncertain"}))
            with (
                patch.object(review, "evaluate", side_effect=[good] + [ValueError("bad")] * 3),
                self.assertRaises(RuntimeError),
            ):
                review.run([source], out, 1, 1)
            queue = out / "flags.json"
            self.assertFalse(queue.exists())
            with patch.object(review, "evaluate", return_value=alert) as worker:
                review.run([source], out, 1, 1)
                self.assertEqual(worker.call_count, 1)
            self.assertEqual(
                json.loads(queue.read_text()),
                {
                    "reviewed": 2,
                    "flags": [{"trace": str(source), "step": 2, "review": "trace-001/002.json"}],
                },
            )

    def test_invalid_answer_is_never_a_pass(self):
        for change in [
            {"grounding": 0},
            {"grounding": 6},
            {"emotion": True},
            {"evidence": " "},
            {"issue": "pass"},
            {"extra": 1},
        ]:
            with self.assertRaises(ValueError):
                review.Review(**(answer() | change))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review.time, "sleep"),
            patch.object(review, "evaluate", side_effect=ValueError("bad response")) as worker,
        ):
            path = Path(tmp) / "result.json"
            with self.assertRaises(ValueError):
                review.review_one(path, "message")
            self.assertFalse(path.exists())
            self.assertEqual(worker.call_count, 3)
