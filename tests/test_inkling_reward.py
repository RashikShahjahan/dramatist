"""Exercise the free Tinker reward path without a network or credentials."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from dramatist.rl import inkling, rewards, zero_group


def response(text, stop="stop"):
    sequence = SimpleNamespace(tokens=list(text), stop_reason=stop)
    return SimpleNamespace(sequences=[sequence])


class FakeRenderer:
    stop = (90, 91)

    def encode(self, messages, prefix):
        return list(json.dumps(messages) + prefix)

    def decode(self, sequence):
        return "".join(sequence.tokens)


class TestInklingTokens(unittest.TestCase):
    def test_strip_trailing_stops_reject_embedded_special_tokens(self):
        renderer = inkling._Renderer.__new__(inkling._Renderer)
        renderer.stop = [10, 11]
        renderer.tok = SimpleNamespace(
            is_special_token=lambda token: token >= 10,
            decode=lambda tokens: "".join(map(str, tokens)),
        )
        self.assertEqual(renderer.decode(SimpleNamespace(tokens=[7, 10, 11])), "7")
        for tokens in ([10], [7, 10, 2], [12, 4]):
            with self.assertRaises(ValueError):
                renderer.decode(SimpleNamespace(tokens=tokens))


class TestInklingReward(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "usage" / "inkling.jsonl"
        self.sample = AsyncMock()
        self.sampler = AsyncMock(return_value=SimpleNamespace(sample=self.sample))
        sdk = SimpleNamespace(
            ServiceClient=Mock(return_value=SimpleNamespace(create_sampling_client=self.sampler)),
            types=SimpleNamespace(
                ModelInput=SimpleNamespace(from_ints="".join),
                SamplingParams=SimpleNamespace,
            ),
        )
        self.enterContext(patch.dict(sys.modules, {"tinker": sdk}))
        self.enterContext(patch.object(inkling, "_Renderer", FakeRenderer))
        self.judge = await inkling.InklingJudge(self.path, concurrency=2).connect()

    async def score(self):
        return await rewards.score(
            self.judge, "private rubric", [{"role": "user", "content": "secret"}], "private reply"
        )

    def logs(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    async def test_scalar_path_and_private_usage(self):
        self.sampler.assert_awaited_once_with(
            base_model="thinkingmachines/Inkling-2-Mini:peft:65536:free"
        )
        self.sample.return_value = response("10}")
        self.assertEqual(await self.score(), 10)
        request = self.sample.await_args.kwargs
        self.assertEqual(request["num_samples"], 1)
        self.assertTrue(request["prompt"].endswith('{"score":'))
        self.assertEqual(request["sampling_params"].max_tokens, 128)
        self.assertEqual(request["sampling_params"].temperature, 0)
        self.assertEqual(request["sampling_params"].stop, FakeRenderer.stop)
        (entry,) = self.logs()
        self.assertTrue(entry["valid"])
        self.assertEqual(entry["prompt"], len(request["prompt"]))
        self.assertEqual(entry["output"], 3)
        self.assertEqual(entry["model"], self.judge.model)
        self.assertNotIn("private", self.path.read_text())
        self.assertNotIn("secret", self.path.read_text())

    async def test_group_response_and_retry(self):
        self.sample.side_effect = [response("4,5,6]}"), response("1,2,2,10]}")]
        result = await rewards.request(
            self.judge,
            "rubric",
            {"candidates": ["a", "b", "c", "d"]},
            None,
            zero_group.parse_scores,
            128,
        )
        self.assertEqual(result, [1, 2, 2, 10])
        self.assertTrue(self.sample.await_args.kwargs["prompt"].endswith('{"scores":['))
        self.assertEqual([row["valid"] for row in self.logs()], [False, True])
        self.assertEqual(self.logs()[-1]["task"], "group_diversity")

    async def test_group_retry_labels_all_four_and_remaps_keys(self):
        self.sample.side_effect = [
            response("1,2,3]}"),
            response("1,2,3]}"),
            response('9,"C":0,"D":10,"B":9}'),
        ]
        data = {
            "history": [{"role": "user", "content": "Hello"}],
            "candidates": ["same", "same", "third", "fourth"],
        }
        scores = await rewards.request(
            self.judge,
            'rubric\nReturn exactly one JSON object with a "scores" array',
            data,
            None,
            zero_group.parse_scores,
            128,
        )
        self.assertEqual(scores, [9, 9, 0, 10])
        prompt = self.sample.await_args.kwargs["prompt"]
        self.assertTrue(prompt.endswith('{"A":'))
        system, user = json.loads(prompt.removesuffix('{"A":'))
        self.assertIn("rubric", system["content"])
        self.assertNotIn("array", system["content"])
        labelled = json.loads(user["content"])
        self.assertEqual(labelled["history"], data["history"])
        self.assertEqual(labelled["candidates"], dict(zip("ABCD", data["candidates"])))
        self.assertEqual([row["format"] for row in self.logs()], ["array", "array", "labelled"])

    async def test_group_retry_never_fills_missing_or_invalid_scores(self):
        self.sample.side_effect = [
            response("1,2,3]}"),
            response("1,2,3,4,5]}"),
            response('3,"B":2,"C":1,"C":4}'),
            response('3,"B":2,"C":1,"D":4,"D":5}'),
            response('3,"B":2,"C":1,"D":false}'),
            response('3,"B":2,"C":1,"D":11}'),
        ]
        with self.assertRaisesRegex(RuntimeError, "after retries"):
            await rewards.request(
                self.judge,
                "rubric",
                {"candidates": list("abcd")},
                None,
                zero_group.parse_scores,
                128,
            )
        self.assertFalse(any(row["valid"] for row in self.logs()))

    async def test_strict_retries_and_digit_only_recovery(self):
        self.sample.side_effect = [
            response("11}"),
            response('6"}'),
            response("10}", "length"),
            response('7,"score":8}'),
            response("8/10"),
            response("0"),
        ]
        self.assertEqual(await self.score(), 0)
        self.assertEqual([r["valid"] for r in self.logs()], [False] * 5 + [True])
        self.assertNotIn("8/10", self.path.read_text())
        self.assertIn("only the integer", self.sample.await_args.kwargs["prompt"])

    async def test_retries_end_without_fabricating_scores(self):
        self.sample.return_value = response("true}")
        with self.assertRaisesRegex(RuntimeError, "after retries"):
            await self.score()
        self.assertEqual(self.sample.await_count, inkling.ATTEMPTS)
        self.assertFalse(any(e["valid"] for e in self.logs()))

    async def test_authentication_stops_immediately(self):
        error = RuntimeError("sensitive provider message")
        error.status_code = 401
        self.sample.side_effect = error
        with self.assertRaises(RuntimeError):
            await self.score()
        self.assertEqual(self.sample.await_count, 1)
        self.assertNotIn("sensitive", self.path.read_text())
        self.assertFalse(self.logs()[0]["valid"])

    async def test_transient_error_recovers_and_limits_concurrency(self):
        active = peak = 0

        async def sample(**kwargs):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0)
            active -= 1
            return response("3}")

        self.sample.side_effect = sample
        self.assertEqual(await asyncio.gather(*(self.score() for _ in range(5))), [3] * 5)
        self.assertEqual(peak, 2)
        self.sample.side_effect = [TimeoutError(), response("7}")]
        with patch.object(inkling.asyncio, "sleep", new_callable=AsyncMock) as delay:
            self.assertEqual(await self.score(), 7)
            delay.assert_awaited_once()
        self.assertEqual(self.logs()[-2]["error"], "TimeoutError")

    async def test_only_pinned_model_and_supported_schema(self):
        with self.assertRaises(ValueError):
            inkling.InklingJudge(self.path, concurrency=0)
        judge = inkling.InklingJudge(self.path)
        judge.model = "thinkingmachines/Inkling-2-Mini"
        with self.assertRaisesRegex(ValueError, "free"):
            await judge.connect()
        self.sampler.assert_awaited_once()
        with self.assertRaises(ValueError):
            await self.judge.complete(
                [], max_tokens=128, temperature=0, parse_json=json.loads, json_schema={}
            )
        self.sample.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
