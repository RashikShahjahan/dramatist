"""Variant B uses blinded local groups and no inter-conversation history."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from dramatist.common.profiles import read_json
from dramatist.rl import inkling, rewards, zero_group, zero_repeat
from experiments.zero import calibrate_zero_e3 as calibration


class TestGroup(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plan = zero_repeat.make_plan(zero_group.study(), "275m")
        self.history = [{"role": "user", "content": "Who are you?"}]

    def test_strict_score_vector(self):
        for bad in (
            "[1,2,3,4]",
            '{"scores":[4,5,6,7],"scores":[4,5,6,7]}',
            '{"scores":[1,2,true,3]}',
            '{"scores":[11,2,3,4]}',
            '{"scores":[4,5,6]}',
            '{"scores":[1,2,3,4,5]}',
            '{"scores":[1,2,3,4.0]}',
        ):
            with self.assertRaises(ValueError):
                zero_group.parse_scores(bad)

    async def test_order_and_resume_checks(self):
        cache = {}
        judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(return_value=[1, 3, 0, 10]))
        candidates = ["one", "two", "three", "four"]

        async def compare(group):
            return await zero_group.compare(judge, self.plan, self.history, group, cache, Mock())

        scores = await compare(candidates)
        shown = json.loads(judge.complete.await_args.args[0][1]["content"])["candidates"]
        self.assertEqual([scores[candidates.index(text)] for text in shown], [1, 3, 0, 10])
        self.assertEqual(await compare(candidates), scores)
        with self.assertRaisesRegex(ValueError, "four replies"):
            await compare(candidates[:3])
        with self.assertRaisesRegex(ValueError, "Cached comparison"):
            await compare(candidates[::-1])
        self.plan["comparison"]["rubric"] += "new"
        with self.assertRaisesRegex(ValueError, "Cached comparison"):
            await compare(candidates)
        self.assertEqual(judge.complete.await_count, 1)

    async def test_quality_veto_applies_at_max_diversity(self):
        with self.assertRaisesRegex(ValueError, "group score"):
            await rewards.assess(None, self.plan, self.history, {}, Mock())
        for candidate, scores in [("I am software.", [0, 10, 10, 0]), (" ", [10] * 4)]:
            row = {"text": candidate}
            judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(side_effect=scores))
            await rewards.assess(judge, self.plan, self.history, row, Mock(), diversity=10)
            self.assertEqual(row["reward"], 0)

    async def test_calibration_blinding_and_replay(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(calibration, "verify"))
        tok = self.enterContext(patch.object(calibration, "Tokenizer")).from_file.return_value
        tok.encode.return_value.ids = [1]
        tok.token_to_id.return_value = 2
        self.enterContext(patch.object(zero_repeat, "check_e3_split", return_value={"prompts": []}))
        manifest, tokenizer = calibration.prepare("450m", folder, variant_b=True)

        async def complete(messages, **kwargs):
            data = json.loads(messages[1]["content"])
            if "candidates" in data:
                self.assertEqual(len(data["candidates"]), 4)
                self.assertEqual(set(data), {"history", "candidates"})
                return [5] * 4
            return 7

        judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(side_effect=complete))
        self.enterContext(patch.object(inkling.InklingJudge, "connect", return_value=judge))
        with redirect_stdout(StringIO()):
            await calibration.calibrate(folder, manifest, tokenizer)
            await calibration.verify_saved(folder, manifest, tokenizer)
        self.assertEqual(judge.complete.await_count, 216)
        self.assertEqual(len(read_json(folder / "scores.json")["groups"]), 24)
