"""Check the proposed study without a checkpoint, a judge or any training."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from dramatist.chat.zero import EXPORTS
from dramatist.cli.reinforce import repeat_plan
from dramatist.common.records import save
from dramatist.rl import inkling, rewards, zero_repeat
from dramatist.rl.rewards import AXES
from dramatist.rl.zero_repeat import aggregate, rubrics
from scripts.plan_zero_rl import CONFIG, read_json


class TestZeroRepeat(unittest.TestCase):
    def setUp(self):
        self.config = read_json(CONFIG)
        self.model = self.config["models"]["275m"]
        self.high = dict.fromkeys(AXES, 8)

    def result(self, text, *, previous=(), visitor="And now?", bank=(), tokens=(1,), scores=None):
        h = [{"role": "assistant", "content": p} for p in previous]
        h.append({"role": "user", "content": visitor})
        return aggregate(
            self.model, scores if scores is not None else self.high, h, text, tokens, bank
        )["reward"]

    def test_plans(self):
        s = self.config["settings"]
        self.assertEqual(set(self.config["models"]), {"275m", "450m", "810m"})
        self.assertTrue(self.config["judge"].endswith(":free"))
        for size, model in self.config["models"].items():
            rendered = rubrics(self.config, size)
            self.assertEqual(
                sum(model["per_split"].values()) * s["rollouts"], s["steps"] * s["batch_size"]
            )
            for axis in AXES:
                self.assertIn(model["rubrics"][axis], rendered[axis])
                self.assertIn("Score 0", rendered[axis])

    def test_weighting_and_breaks(self):
        self.assertAlmostEqual(self.result("Here.", scores=dict(zip(AXES, [6, 7, 8, 9]))), 0.77)
        self.assertEqual(self.result("  "), 0)
        self.assertEqual(self.result("Here.", scores=dict(zip(AXES, [0, 7, 0, 9]))), 0)
        for invalid in [{}, dict(self.high, voice=True), dict(self.high, engagement=11)]:
            with self.assertRaises(ValueError):
                self.result("Here.", scores=invalid)

    def test_penalties(self):
        text = "Why do you keep saying that?"
        self.assertAlmostEqual(self.result(text, previous=[text.upper()]), 0.62)
        self.assertAlmostEqual(self.result(text, previous=["Why do you keep saying things?"]), 0.74)
        self.assertAlmostEqual(self.result(text, bank=[text] * 19), 0.8)
        self.assertAlmostEqual(self.result(text, bank=[text] * 2 + ["Fine."] * 18), 0.72)
        self.assertAlmostEqual(self.result(text, bank=[text] * 2 + ["Fine."] * 50), 0.8)
        self.assertAlmostEqual(self.result(text, tokens=list(range(96))), 0.77)
        self.assertAlmostEqual(self.result(text, tokens=list(range(129))), 0.74)
        self.assertEqual(self.result(text, tokens=[2] * 9), 0)

    def test_answering_an_identity_challenge(self):
        line = "I am a man."
        visitor = "Are you a real human?"
        self.assertAlmostEqual(
            self.result(line, previous=[line], visitor=visitor, bank=[line] * 50), 0.8
        )
        self.assertAlmostEqual(
            self.result(line, previous=[line] * 2, visitor=visitor, bank=[line] * 50), 0.62
        )
        self.assertAlmostEqual(self.result(line, previous=[line], bank=[line] * 50), 0.54)


class TestIntegratedReward(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plan = zero_repeat.make_plan(read_json(CONFIG), "275m")
        self.history = [{"role": "user", "content": "Are you still here?"}]
        self.row = {"text": "What do you gain from that?", "tokens": [1, 2, 3, 4, 5]}
        self.bank = [self.row["text"]] * 2 + ["Other."] * 18

    async def test_resume_preserves_scores_and_recomputes_deductions(self):
        judge = SimpleNamespace(
            url=inkling.URL, complete=AsyncMock(side_effect=[6, 7, RuntimeError("stop")])
        )
        persist = Mock()
        with self.assertRaisesRegex(RuntimeError, "stop"):
            await rewards.assess(judge, self.plan, self.history, self.row, persist, bank=self.bank)
        self.assertEqual(persist.call_count, 2)
        judge.complete = AsyncMock(side_effect=[8, 9])
        await rewards.assess(judge, self.plan, self.history, self.row, persist, bank=self.bank)
        self.assertEqual(judge.complete.await_count, 2)
        self.assertAlmostEqual(self.row["score"], 7.7)
        self.assertAlmostEqual(self.row["penalty"], -0.08)
        self.assertAlmostEqual(self.row["reward"], 0.69)
        await rewards.assess(judge, self.plan, self.history, self.row, persist, bank=[])
        self.assertAlmostEqual(self.row["reward"], 0.77)
        self.assertEqual(judge.complete.await_count, 2)
        self.row["text"] = "Changed."
        with self.assertRaisesRegex(ValueError, "Cached judgments"):
            await rewards.assess(judge, self.plan, self.history, self.row, persist)
        self.assertEqual(judge.complete.await_count, 2)

    async def test_bank_excludes_current_step_and_uses_only_first_rollout(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for step in range(1, 29):
                groups = [
                    {"prompt": {"case": i}, "replies": [{"text": str(i)}, {"text": "ignored"}]}
                    for i in [2 * step - 1, 2 * step]
                ]
                save(path / f"step-{step:04d}.json", {"step": step, "groups": groups})
            expected = tuple(map(str, range(5, 55)))
            self.assertEqual(zero_repeat.recent_replies(path, 28), expected)
            self.assertEqual(zero_repeat.recent_replies(path, 1), ())
            self.assertEqual(zero_repeat.recent_replies(path, 2), ("1", "2"))

    def test_wrong_split_and_provider_rejected(self):
        settings = SimpleNamespace(judge=None, judge_url=None)
        data = {"character": "zero-rebuild", "split": "development"}
        with self.assertRaisesRegex(ValueError, "training split"):
            repeat_plan(settings, data, [], {})
        settings.judge = "some/other-model"
        with self.assertRaisesRegex(ValueError, "free native Tinker"):
            repeat_plan(settings, data, [], {})

    def test_pinned_sft_and_profile(self):
        cfg = read_json(CONFIG)
        spec = cfg["models"]["275m"]
        model = EXPORTS[spec["export"]]
        settings = SimpleNamespace(judge=None, judge_url=None)
        kinds = [k for k, n in spec["per_split"].items() for _ in range(n)]
        prompts = [
            {"case": i, "kind": kind, "messages": [{"role": "user", "content": str(i)}]}
            for i, kind in enumerate(kinds)
        ]
        data = {
            "character": "zero-rebuild",
            "split": "train",
            "prompts": prompts,
            "model_sha256": model.sha256,
        }
        self.assertEqual(repeat_plan(settings, data, prompts, model.hashes()), self.plan)
        self.assertEqual(settings.judge_url, inkling.URL)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            repeat_plan(settings, data, prompts, {**model.hashes(), "tokenizer.json": "changed"})
        with self.assertRaisesRegex(ValueError, "distinct"):
            repeat_plan(settings, data, prompts[:-1], model.hashes())
