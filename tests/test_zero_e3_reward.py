"""Exercise the three selected reward plans with synthetic histories and a local judge stub."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from dramatist.cli import reinforce
from dramatist.common.profiles import config
from dramatist.common.records import save
from dramatist.rl import inkling, rewards, zero_repeat


class TestEpochThree(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.study = config("rl/zero-e3")
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "train.json"
        self.version = zero_repeat.E3_VERSION
        self.args = SimpleNamespace(prompts=self.path, judge=None, output=self.folder, resume=False)

    def fixture(self, size):
        model = zero_repeat.checkpoint(self.study, size)
        quotas = self.study["models"][size]["per_split"]
        kinds = [kind for kind, count in quotas.items() for _ in range(count)]
        data = {
            "reward_version": self.version,
            "character": self.study["character"],
            "model_sha256": model.sha256,
            "split": "train",
            "prompts": [
                {"case": i, "kind": kind, "messages": [{"role": "user", "content": str(i)}]}
                for i, kind in enumerate(kinds)
            ],
        }
        save(self.path, data)
        development = self.folder / "development.json"
        save(development, dict(data, split="development"))
        pins = {"train": reinforce.digest(self.path), "development": reinforce.digest(development)}
        self.enterContext(
            patch.object(
                zero_repeat,
                "config",
                side_effect=lambda name: (
                    {size: pins} if name == "rl/zero-e3-data" else config(name)
                ),
            )
        )
        return data, model.hashes()

    def test_matching_split_and_size_required(self):
        for size, selected in zero_repeat.e3_selection()["models"].items():
            with self.subTest(size=size):
                data, hashes = self.fixture(size)
                self.assertEqual(hashes["model.safetensors"], selected["model_sha256"])
                dev = self.folder / "development.json"
                other = zero_repeat.check_e3_split(size, "development", dev)

                def plan(batch=data, checkpoint=hashes):
                    return reinforce.repeat_plan(
                        self.args, batch, batch["prompts"], checkpoint, self.version
                    )

                self.assertEqual(plan(), zero_repeat.make_plan(self.study, size))
                self.assertEqual(self.args.judge_url, inkling.URL)
                with self.assertRaisesRegex(ValueError, "training split"):
                    plan(other)
                with self.assertRaisesRegex(ValueError, "Mismatched"):
                    plan(checkpoint={**hashes, "tokenizer.json": "other"})
                with self.assertRaisesRegex(ValueError, "Mismatched"):
                    plan(dict(data, model_sha256="wrong size"))
                with self.assertRaisesRegex(ValueError, "pinned"):
                    plan(checkpoint={**hashes, "model.safetensors": "other"})
                data["prompts"][0]["messages"][0]["content"] = "Unexpected edit."
                save(self.path, data)
                with self.assertRaisesRegex(ValueError, "pinned"):
                    plan()

    def test_variant_b_reuses_frozen_data_and_requires_four_alternatives(self):
        for size in self.study["models"]:
            data, hashes = self.fixture(size)
            self.args.rollouts = 4
            result = reinforce.repeat_plan(self.args, data, data["prompts"], hashes, "zero-e3-b")
            self.assertEqual(result["comparison"]["rollouts"], 4)
            self.assertEqual(result["reward"]["weights"], self.study["models"][size]["weights"])
            self.assertNotIn("penalties", result["reward"])
            self.args.rollouts = 2
            with self.assertRaisesRegex(ValueError, "four rollouts"):
                reinforce.repeat_plan(self.args, data, data["prompts"], hashes, "zero-e3-b")

    def test_study_prompts_never_default_to_http(self):
        self.fixture("275m")
        for version in (None, "mc-split", zero_repeat.VERSION):
            self.args.reward_version = version
            with self.assertRaisesRegex(ValueError, self.version):
                reinforce.setup(self.args)

    def test_identity_exemption_is_narrow(self):
        scores = dict.fromkeys(rewards.AXES, 8)
        for spec in self.study["models"].values():
            for visitor, answer, penalty in [
                ("Are you really a person?", "I am a man.", False),
                ("A man lost his keys. What do you think?", "I am a man.", True),
                ("You're a chatbot.", "I am a man.", False),
                ("Are you human?", "I am a man. Answer me.", True),
            ]:
                history = [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": visitor},
                ]
                result = zero_repeat.aggregate(spec, scores, history, answer, [1], [])
                self.assertEqual("duplicate" in result["deductions"], penalty)

    async def test_question_penalty_is_once_per_reply_and_assistant_only(self):
        earlier = "I have already told you. What's the actual problem?"
        history = [
            {"role": "user", "content": "Can I go?"},
            {"role": "assistant", "content": earlier},
            {"role": "user", "content": "The bill changed."},
        ]
        self.assertFalse(zero_repeat.questions("Why? What's that?"))
        for size in self.study["models"]:
            plan = zero_repeat.make_plan(self.study, size)
            spec = plan["reward"]
            self.assertEqual(spec["version"], self.version)
            for candidate, reason in [
                ("So? WHAT’S the actual problem?", "question"),
                ("I have already told you. Well? What's the actual problem?", "question"),
                (earlier, "duplicate"),
                ("Well. Can I go?", None),
            ]:
                with self.subTest(size=size, reason=reason):
                    judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(return_value=8))
                    row = {"text": candidate, "tokens": [1, 2]}
                    await rewards.assess(judge, plan, history, row, Mock())
                    self.assertEqual(judge.complete.await_count, 4)
                    expected = spec["penalties"].get(reason, 0)
                    self.assertAlmostEqual(row["reward"], 0.8 - expected)
                    self.assertEqual(row["deductions"].get(reason, 0), expected)
            scores = dict(zip(rewards.AXES, (0, 10, 0, 10)))
            result = zero_repeat.aggregate(spec, scores, history, "Fine.", [1], [])
            self.assertEqual(result["reward"], 0)
