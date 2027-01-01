"""Offline coverage of the Sol seed and Inkling thought boundary."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from dramatist.simulation.browsing import SearchUnavailable
from dramatist.simulation.exploration import Decision, Trace
from experiments.one import seed_pilot as pilot
from tests.test_one import PAGES, simulator


class TestSeedPilot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sol_options_and_selection_are_pinned(self):
        choices = {f: [f"{f} {n}" for n in range(1, 4)] for f in pilot.FAMILIES}
        with patch.object(pilot, "sol", return_value=json.dumps(choices)) as sol:
            batch = pilot.options(self.root)
            self.assertEqual(batch, choices)
            seeds = pilot.select(self.root, batch, [2] * 10)
            self.assertEqual(seeds[0], ["Discovery", "Discovery 2"])
            self.assertEqual(pilot.options(self.root), batch)
            sol.assert_called_once_with(pilot.REQUEST)
            with self.assertRaises(ValueError):
                pilot.select(self.root, batch, [1] * 10)

    async def test_only_visible_state_and_first_valid_decision(self):
        teacher = Mock()
        teacher.sample = AsyncMock(
            side_effect=[
                {"raw": "not json"},
                {"raw": '{"thought":"Try","action":{"op":"open","link":1}}'},
                {"raw": '{"thought":"What else?"}'},
            ]
        )
        session = simulator()
        session.step(Decision(thought="Read a word."))
        (self.root / "samples").mkdir()
        args = (teacher, session.trace, "prompt", self.root, 1, 2)
        for _ in range(2):
            self.assertEqual(await pilot.propose(*args), Decision(thought="What else?"))
        self.assertEqual(teacher.sample.await_count, 3)
        self.assertEqual(len({c.args[1] for c in teacher.sample.await_args_list}), 3)
        for call in teacher.sample.await_args_list:
            system, state = call.args[0]
            self.assertEqual(system["role"], "system")
            self.assertEqual(
                json.loads(state["content"].removeprefix("State JSON\n")), session.trace.visible()
            )
        with self.assertRaises(ValueError):
            await pilot.propose(*args[:-1], 3)

    async def test_search_retry_resumes_same_decision(self):
        teacher = Mock()
        teacher.sample = AsyncMock(
            side_effect=[
                {"raw": '{"thought":"Find a story.","action":{"op":"search","query":"a story"}}'},
                *[{"raw": '{"thought":"What next?"}'}] * 18,
            ]
        )
        folder = self.root / "candidate-01/run-1"
        with (
            ThreadPoolExecutor(1) as pool,
            patch.object(pilot, "sol", side_effect=AssertionError),
            patch.object(
                pilot, "search", side_effect=[SearchUnavailable("outage")] * 4 + [PAGES[0]]
            ) as search,
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("builtins.print"),
        ):
            args = (self.root, 1, 1, "A story.", teacher, simulator().subconscious, pool, pool)
            with self.assertRaises(SearchUnavailable):
                await pilot.trajectory(*args)
            self.assertEqual(teacher.sample.await_count, 1)
            self.assertEqual(len(json.loads((folder / "trace.json").read_text())["events"]), 1)
            await pilot.trajectory(*args)
            await pilot.trajectory(*args)
            self.assertEqual(teacher.sample.await_count, 19)
            self.assertEqual(search.call_count, 5)
            self.assertTrue(all(c == search.call_args for c in search.call_args_list))
            trace = Trace.model_validate_json((folder / "trace.json").read_text())
            self.assertEqual(len(trace.events), 20)
            self.assertEqual(trace.events[0].decision, Decision(thought="A story."))
            self.assertEqual(trace.events[1].result, PAGES[0])
            self.assertEqual(
                json.loads((folder / "teacher.json").read_text())["model"], pilot.MODEL
            )
            with self.assertRaises(ValueError):
                await pilot.trajectory(self.root, 1, 1, "Changed.", *args[4:])
