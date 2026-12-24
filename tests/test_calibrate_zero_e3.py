"""Exercise blinded calibration with no model weights, network or training."""

import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dramatist.common.profiles import read_json
from dramatist.rl import inkling, rewards, zero_repeat
from experiments.zero import calibrate_zero_e3 as study
from experiments.zero import config


class TestCalibration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pairs = config("rl/zero-e3-pairs")
        self.cases = study.examples(self.pairs, set())

    def test_balance_and_disjointness(self):
        self.assertEqual(self.cases, study.examples(self.pairs, set()))
        for category in study.CATEGORIES:
            group = [p for p in self.cases if p["category"] == category]
            self.assertEqual(Counter(p["preferred"] for p in group), {0: 3, 1: 3})
        for p in self.cases:
            self.assertEqual(p["answers"][p["preferred"]], self.pairs[p["case"] - 1]["preferred"])
        deny = study.keys(self.cases[0]["history"][-1:])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            study.examples(self.pairs, deny)
        self.pairs[0]["break_kind"] = "none"
        with self.assertRaisesRegex(ValueError, "Invalid calibration"):
            study.examples(self.pairs, set())

    def test_controlled_repetition_contrasts(self):
        def deductions(reward, case, preferred):
            p = next(p for p in self.cases if p["case"] == case)
            candidate = p["answers"][p["preferred"] if preferred else 1 - p["preferred"]]
            result = zero_repeat.aggregate(
                reward, dict.fromkeys(rewards.AXES, 6), p["history"], candidate, [1], []
            )
            return {k for k, v in result["deductions"].items() if v}

        spec = config("rl/zero-e3")
        for size in spec["models"]:
            reward = zero_repeat.make_plan(spec, size)["reward"]
            self.assertEqual(deductions(reward, 1, True), set())
            for case, penalty in [(19, "duplicate"), (20, "opener"), (21, "question")]:
                self.assertEqual(deductions(reward, case, True), set())
                self.assertEqual(deductions(reward, case, False), {penalty})

    async def test_blinding_and_cached_replay(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(study, "verify"))
        profiles = {
            "rl/zero-e3": config("rl/zero-e3"),
            "rl/zero-e3-pairs": self.pairs,
            "rl/zero-e3-data": {"450m": {}, "810m": {}},
        }
        self.enterContext(patch.object(study, "config", side_effect=profiles.__getitem__))
        mock_split = self.enterContext(patch.object(zero_repeat, "check_e3_split"))
        mock_split.return_value = {"prompts": []}
        tok = self.enterContext(patch.object(study, "Tokenizer")).from_file.return_value
        tok.encode.return_value.ids = [1, 2]
        tok.token_to_id.return_value = 3
        judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(return_value=6))
        self.enterContext(patch.object(inkling.InklingJudge, "connect", return_value=judge))
        self.enterContext(redirect_stdout(StringIO()))
        manifest, tokenizer = study.prepare("450m", folder)
        self.assertEqual(mock_split.call_count, 2)
        judge.complete.assert_not_awaited()
        await study.calibrate(folder, manifest, tokenizer)
        self.assertEqual(judge.complete.await_count, 192)
        for call in judge.complete.await_args_list:
            system, user = call.args[0]
            self.assertIn(system["content"], manifest["plan"]["rubrics"].values())
            self.assertEqual(set(json.loads(user["content"])), {"history", "candidate"})
        await study.verify_saved(folder, manifest, tokenizer)
        self.assertEqual(judge.complete.await_count, 192)
        report = read_json(folder / "summary.json")
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["missed_breaks"]), 12)
        self.assertGreater(report["totals"]["tie"], 0)
        with self.assertRaisesRegex(ValueError, "Frozen calibration"):
            study.prepare("810m", folder)
