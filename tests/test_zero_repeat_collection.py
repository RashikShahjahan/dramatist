"""Integration checks on cached replies. No optimizer, model load or remote judge."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import mlx.core as mx
from mlx.utils import tree_flatten

from dramatist.common.profiles import read_json
from dramatist.common.records import save
from dramatist.rl import inkling, trainer, zero_repeat
from dramatist.rl.lora import attach_lora, merge_lora
from experiments.zero import config
from experiments.zero.evaluate_zero_e3 import restore_step
from tests import test_fast_paths


class TestRepeatCollection(unittest.IsolatedAsyncioTestCase):
    def test_evaluation_restores_only_requested_adapter(self):
        settings = config("rl/zero-e3")["settings"]

        def base():
            mx.random.seed(1)
            model = test_fast_paths.TestMetal.small_model()
            model.set_dtype(mx.bfloat16)
            model.eval()
            return model

        model, restored = base(), base()
        attach_lora(model, settings["rank"], settings["alpha"], settings["dropout"])
        weights = {
            k: mx.full(x.shape, 0.01, dtype=mx.bfloat16)
            for k, x in tree_flatten(model.trainable_parameters())
        }
        self.assertTrue(weights)
        model.load_weights(list(weights.items()), strict=False)
        model.eval()
        merge_lora(model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state-0025.safetensors"
            saved = {"master." + k: x.astype(mx.float32) for k, x in weights.items()}
            mx.save_safetensors(str(path), {**saved, "optimizer.step": mx.array(25)})
            restore_step(restored, path, settings)
        actual = dict(tree_flatten(restored.parameters()))
        for key, expected in tree_flatten(model.parameters()):
            self.assertTrue(mx.array_equal(expected, actual[key]).item(), key)

    def test_snapshots_remain_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            latest = Path(folder) / "latest.safetensors"
            latest.write_bytes(b"step 25")
            trainer.preserve_state(latest, 25)
            trainer.preserve_state(latest, 25)
            tmp = latest.with_suffix(".tmp")
            tmp.write_bytes(b"step 26")
            tmp.replace(latest)
            self.assertEqual((Path(folder) / "state-0025.safetensors").read_bytes(), b"step 25")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                trainer.preserve_state(latest, 25)

    async def test_resume_on_archived_step(self):
        for name, size in [("rl/zero-repeat", "275m"), ("rl/zero-e3", "450m")]:
            with self.subTest(name=name, size=size):
                await self.check_resume(zero_repeat.make_plan(config(name), size))

    async def check_resume(self, plan):
        args = SimpleNamespace(rollouts=4, concurrency=1)
        motif = "What do you gain from that?"
        prompts = [
            {"case": i, "messages": [{"role": "user", "content": "What's that?"}]} for i in [21, 22]
        ]
        batch = {
            "step": 11,
            "groups": [
                {
                    "prompt": p,
                    "index": i,
                    "replies": [
                        {"tokens": [1], "text": text}
                        for text in [motif, "No.", "You tell me.", "I am here."]
                    ],
                }
                for i, p in enumerate(prompts)
            ],
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(trainer, "sample", side_effect=AssertionError),
        ):
            path = Path(folder) / "step-0011.json"
            for step in range(1, 11):
                save(
                    path.parent / f"step-{step:04d}.json",
                    {
                        "step": step,
                        "groups": [
                            {
                                "prompt": {"case": i},
                                "replies": [{"text": motif if i <= 2 else "Fine."}],
                            }
                            for i in [step * 2 - 1, step * 2]
                        ],
                    },
                )
            judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(return_value=7))
            save(path, copy.deepcopy(batch))

            async def collect():
                return await trainer.collect(
                    path, None, None, prompts, [0, 1], judge, plan, args, 11
                )

            result = await collect()
            self.assertEqual(judge.complete.await_count, 32)
            expected = 0.7 - plan["reward"]["penalties"]["motif"]
            self.assertAlmostEqual(result["groups"][0]["replies"][0]["reward"], expected)
            self.assertLess(result["groups"][0]["replies"][0]["advantage"], 0)
            partial = read_json(path)
            del partial["groups"][0]["replies"][0]["axis_scores"]["voice"]
            save(path, partial)
            self.assertEqual(await collect(), result)
            self.assertEqual(judge.complete.await_count, 33)
            self.assertEqual(await collect(), result)
            self.assertEqual(judge.complete.await_count, 33)

    async def test_group_comparisons_without_any_prior_history_or_penalties(self):
        import json

        from dramatist.rl import rewards, zero_group

        plan = zero_repeat.make_plan(zero_group.study(), "810m")
        self.assertNotIn("penalties", plan["reward"])
        args = SimpleNamespace(rollouts=4, concurrency=1)
        prompts = [
            {"case": i, "messages": [{"role": "user", "content": f"Question {i}"}]}
            for i in range(2)
        ]
        replies = ["First", "Second", "Third", "Fourth"]
        batch = {
            "step": 57,
            "groups": [
                {
                    "prompt": p,
                    "index": i,
                    "replies": [{"text": text, "tokens": [1] * 160} for text in replies],
                }
                for i, p in enumerate(prompts)
            ],
        }

        async def complete(messages, **kwargs):
            data = json.loads(messages[1]["content"])
            if "candidates" in data:
                self.assertEqual(set(data), {"history", "candidates"})
                self.assertEqual(kwargs["parse_json"], zero_group.parse_scores)
                return [[0, 5, 10, 10][replies.index(t)] for t in data["candidates"]]
            self.assertEqual(set(data), {"history", "candidate"})
            return 8

        judge = SimpleNamespace(url=inkling.URL, complete=AsyncMock(side_effect=complete))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(zero_repeat, "recent_replies", side_effect=AssertionError),
            patch.object(zero_repeat, "aggregate", side_effect=AssertionError),
            patch.object(rewards, "repetition_penalty", side_effect=AssertionError),
        ):
            path = Path(folder) / "step-0057.json"
            save(path, batch)

            async def collect():
                return await trainer.collect(
                    path, None, None, prompts, [0, 1], judge, plan, args, 57
                )

            result = await collect()
            self.assertEqual(judge.complete.await_count, 34)
            for group in result["groups"]:
                rows = group["replies"]
                self.assertEqual([r["diversity"] for r in rows], [0, 5, 10, 10])
                self.assertEqual([round(r["reward"], 2) for r in rows], [0.64, 0.72, 0.8, 0.8])
                self.assertEqual(rows[2]["advantage"], rows[3]["advantage"])
                self.assertLess(rows[0]["advantage"], 0)
            self.assertEqual(await collect(), result)
            self.assertEqual(judge.complete.await_count, 34)
            partial = read_json(path)
            del partial["groups"][1]["replies"][0]["axis_scores"]["voice"]
            save(path, partial)
            self.assertEqual(await collect(), result)
            self.assertEqual(judge.complete.await_count, 35)
