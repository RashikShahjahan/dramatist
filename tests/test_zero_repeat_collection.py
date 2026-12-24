"""Integration checks on cached replies. No optimizer, model load or remote judge."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dramatist.common.profiles import config, read_json
from dramatist.common.records import save
from dramatist.rl import inkling, trainer, zero_repeat


class TestRepeatCollection(unittest.IsolatedAsyncioTestCase):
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
