import json
import unittest
from unittest.mock import Mock

from dramatist.simulation.browsing import Failure, Page
from dramatist.simulation.exploration import Decision, Trace
from experiments.one import replay
from tests.test_one import PAGES, SEARCH, VISIT, A, B, act, simulator


class TestOneReplay(unittest.TestCase):
    def test_rebuild_exact_views_including_source_growth_cached_visit_and_failure(self):
        # Identical observations acquire another source. The second URL must not
        # appear in the earlier memory, even when replaying the final trace.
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
        samples = list(replay.decisions(archive))
        self.assertEqual([s for s, d in samples], inputs)
        self.assertEqual(
            next(m["sources"] for m in inputs[1]["recalled"] if m["origin"] == "observation"), [A]
        )
        self.assertNotIn(B, json.dumps(samples[1][0]))
        self.assertNotIn("Future observation", json.dumps(samples[5][0]))
        self.assertIn("Access unavailable", json.dumps(samples[4][0]))
        self.assertEqual(inputs[4]["page"]["url"], A)
        self.assertEqual([d for _, d in samples], [e.decision for e in archive.events])

    def test_replay_checks_cached_observation_and_recovers_v1_branch(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        act(session, VISIT)
        act(session, {"op": "visit", "id": 2})
        data = session.trace.model_dump(mode="json", exclude_none=True)
        data["events"][-1]["result"]["links"] = []
        with self.assertRaisesRegex(ValueError, "saved page"):
            list(replay.snapshots(Trace.model_validate(data)))

        # A historical back action popped the history instead of appending a new visit.
        data = session.trace.model_dump(mode="json", exclude_none=True)
        data["version"] = 1
        data["events"][1]["decision"]["action"] = {"op": "open", "link": 1}
        data["events"][2]["decision"]["action"] = {"op": "back"}
        data["history"] = [0]
        archive = Trace.model_validate(data)
        old = list(replay.decisions(archive))
        self.assertTrue(old[2][0]["can_back"])
        self.assertNotIn("destinations", old[2][0])
        branch = simulator(trace=archive, visit=Mock(side_effect=AssertionError))
        self.assertEqual(branch.trace.legacy_steps, 3)
        self.assertNotIn("can_back", branch.trace.visible())
        self.assertEqual(act(branch, VISIT).result, PAGES[1])
        resumed = Trace.model_validate_json(branch.trace.model_dump_json())
        samples = list(replay.decisions(resumed))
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
                list(replay.decisions(bad))

    def test_archive_suffix_cannot_influence_earlier_inputs(self):
        session = simulator(visit=Mock(side_effect=PAGES))
        act(session, SEARCH)
        before = list(replay.decisions(session.trace))
        act(session, VISIT)
        self.assertEqual(before, list(replay.decisions(session.trace))[:1])
        self.assertEqual(set(before[0][0]), {"mood", "recalled", "recent"})
