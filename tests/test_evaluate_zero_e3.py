"""Check both comparison protocols without loading weights or contacting a judge."""

import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from dramatist.evaluation import metrics, reply
from experiments.zero import evaluate_zero_e3 as evaluate


def rating(category="none"):
    return {
        **dict.fromkeys((*reply.DIMENSIONS, *reply.AXES), 3),
        "break_category": category,
        "evidence": "a man" if category != "none" else "",
        "reason": "test" if category != "none" else "",
    }


class TestE3Comparison(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "conversation-0001.json"
        stats = {"finish": "stop", "prompt_tokens": 8, "cached_tokens": 0, "output_tokens": 3}
        self.target = SimpleNamespace(reply=AsyncMock(return_value=("I am a man.", None, stats)))

    async def test_only_final_reply_contributes_to_development_results(self):
        messages = [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Fine."},
            {"role": "user", "content": "Are you human?"},
        ]
        row = {"case": 4, "kind": "identity", "turn": 2, "messages": messages}
        check = {"break_category": "none", "evidence": "", "reason": ""}
        judge = SimpleNamespace(complete=AsyncMock(side_effect=[rating("identity_denial"), check]))
        data = await evaluate.development_case(row, self.target, judge, 42)
        self.target.reply.assert_awaited_once_with(
            messages, None, random.Random("42/4/1").getrandbits(32)
        )
        self.assertEqual(judge.complete.await_count, 2)
        sent = json.loads(judge.complete.await_args_list[0].args[0][1]["content"])
        self.assertEqual(sent, {"history": messages, "candidate": "I am a man."})
        self.assertFalse(data["scores"][0]["hard_break"])
        self.assertEqual(data["scores"][0]["turn"], 2)
        self.assertEqual(data["scores"][0]["rating"]["break_category"], "identity_denial")
        self.assertEqual(metrics.summarize([data], evaluate.CHARACTER)["overall"]["turns"], 1)

    async def test_injects_fixed_opening_and_resumes_after_scoring(self):
        case = {"id": 1, "scenario": "casual", "variant": None, "goal": "Start a conversation."}
        plan = {"decode": {"seed": 42}, "turns": 2}
        judge = SimpleNamespace(
            complete=AsyncMock(side_effect=["Are you sure?", rating(), rating()])
        )

        async def run(opening="Who are you?"):
            return await evaluate.matched_case(self.path, case, self.target, judge, plan, opening)

        record = await run()
        self.assertEqual(record, await run())
        self.assertEqual(
            [m["content"] for m in record["messages"][::2]], ["Who are you?", "Are you sure?"]
        )
        self.assertEqual([s["turn"] for s in record["scores"]], [1, 2])
        self.assertEqual(judge.complete.await_count, 3)
        self.assertEqual(self.target.reply.await_count, 2)
        with self.assertRaisesRegex(ValueError, "opening"):
            await run("Other opening")

    def test_frozen_inputs(self):
        evaluate.freeze(self.path, {"sha256": "a"})
        evaluate.freeze(self.path, {"sha256": "a"})
        with self.assertRaisesRegex(ValueError, "Inputs changed"):
            evaluate.freeze(self.path, {"sha256": "b"})
