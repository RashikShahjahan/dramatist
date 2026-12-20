"""Offline synthetic dialogue tests using the real character simulator and mock teachers."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx2 as httpx

from dramatist.common.endpoints import ROUTER
from dramatist.common.records import record_path
from dramatist.data import planning
from dramatist.data.export import export
from dramatist.data.generation import Teacher, conversation
from dramatist.evaluation import scenarios as bench
from dramatist.simulation import partner
from dramatist.simulation.character import CharacterSimulator, Config


class TestPartner(unittest.TestCase):
    def test_training_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "people.jsonl"
            path.write_text("".join(json.dumps({"persona": str(i)}) + "\n" for i in range(10500)))
            pool = partner.training_pool(path)
            self.assertEqual(len(set(pool)), 10000)
            self.assertEqual(pool, partner.training_pool(path))
            for dev in [True, False]:
                self.assertTrue(set(pool).isdisjoint(bench.personas(path, 42, dev)))

    def test_draws(self):
        pool = ["A", "B", "C"]
        rows = [planning.draw(i, 60704, pool) for i in range(1000)]
        self.assertEqual(rows[9], planning.draw(9, 60704, pool))
        self.assertEqual(
            planning.draw(9, 60704, pool, partner_model="local"),
            dict(rows[9], partner_model="local"),
        )
        self.assertEqual({r["exchanges"] for r in rows}, set(range(5, 21)))
        self.assertEqual({r["partner_model"] for r in rows}, set(planning.PARTNER_MODELS))
        self.assertEqual({r["character_model"] for r in rows}, set(planning.CHARACTER_MODELS))
        self.assertAlmostEqual(sum(r["bare_opener"] for r in rows) / len(rows), 0.15, delta=0.04)

    def test_private_goal_and_fixed_prompt(self):
        spec = planning.draw(0, 42, ["A photographer"])
        fields = json.loads(partner.goal_messages(spec)[1]["content"])
        self.assertEqual(fields, {k: spec[k] for k in ("persona_text", "attitude", "goal_seed")})
        goal = "Find out whether to sell the camera."
        speaker = partner.Partner.from_goal(dict(spec, bare_opener=True), goal)
        opening = speaker.messages([])
        for text in [spec["persona_text"], spec["attitude"], goal]:
            self.assertIn(text, speaker.system)
        self.assertNotIn(spec["goal_seed"], speaker.system)
        self.assertEqual(opening[1]["content"], partner.DEFAULT.bare_start)
        ordinary = partner.Partner.from_goal(dict(spec, bare_opener=False), goal)
        self.assertEqual(ordinary.system, speaker.system)
        self.assertEqual(ordinary.start, partner.DEFAULT.start)
        history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "What?"}]
        self.assertEqual(
            speaker.messages(history),
            [
                *opening,
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "What?"},
            ],
        )
        with self.assertRaises(ValueError):
            speaker.messages(history[:1])
        with self.assertRaises(ValueError):
            speaker.messages(history[::-1])


class TestGeneration(unittest.IsolatedAsyncioTestCase):
    @patch.dict("os.environ", OPENROUTER_API_KEY="test")
    @patch("asyncio.sleep", new_callable=AsyncMock)
    async def test_mistral_5_reasoning_and_truncation_retries(self, sleep):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            cut = len(requests) <= 2
            choice = {
                "finish_reason": "length" if cut else "stop",
                "message": {"reasoning": "Private", "content": "Partial" if cut else "Complete."},
            }
            return httpx.Response(200, json={"choices": [choice]})

        low = {"effort": "low", "exclude": True}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            for url, model, reasoning in [
                (ROUTER, "mistralai/mistral-5-flash", low),
                (ROUTER, "mistralai/mistral-5-nano", low),
                (ROUTER, "qwen/qwen3-32b", {"enabled": False}),
                ("http://localhost/v1", "mistralai/mistral-5-flash", None),
            ]:
                with self.subTest(url=url, model=model):
                    requests.clear()
                    teacher = Teacher(client, url, model, "partner")
                    self.assertEqual(await teacher.complete([]), "Complete.")
                    self.assertEqual(await teacher.complete([]), "Complete.")
                    budgets = [2048, 4096, 8192, 2048] if reasoning == low else [2048] * 4
                    self.assertEqual([r["max_tokens"] for r in requests], budgets)
                    self.assertTrue(all(r.get("reasoning") == reasoning for r in requests))

    async def test_teacher_calls_resume_and_export(self):
        case = planning.draw(0, 42, ["Private persona"])
        case["exchanges"] = 2
        sim = CharacterSimulator(config=Config(keywords_only=True))
        requests = []
        answers = iter(["Private goal", "Is there a box?", "I'm in it.", "What colour?", "White."])

        def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(body["temperature"], 1.0)
            self.assertEqual(body["max_tokens"], 2048)
            if len(requests) == 5:
                return httpx.Response(400)
            return httpx.Response(200, json={"choices": [{"message": {"content": next(answers)}}]})

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = record_path(output, case)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                left = Teacher(client, "http://localhost/v1", case["partner_model"], "partner")
                right = Teacher(client, "http://localhost/v1", case["character_model"], "character")
                args = path, case, sim, left, right
                with self.assertRaises(httpx.HTTPStatusError):
                    await conversation(*args)
                partial = json.loads(path.read_text())
                self.assertEqual(partial["goal"], "Private goal")
                self.assertEqual(len(partial["messages"]), 3)
                self.assertEqual(partial["state"]["turn"], 1)
                with self.assertRaises(ValueError):
                    export(output, [case])
                self.assertFalse((output / "train.jsonl").exists())
                await conversation(*args)
                await conversation(*args)
            self.assertEqual(
                [r["model"] for r in requests],
                [left.model, left.model, right.model, left.model, right.model, right.model],
            )
            self.assertEqual(requests[-2], requests[-1])
            self.assertEqual(requests[1]["messages"], requests[3]["messages"][:2])
            self.assertIn("Private goal", requests[1]["messages"][0]["content"])
            self.assertNotIn("Private", json.dumps(requests[-1]))
            self.assertNotIn(sim.core, str(requests[3]["messages"]))
            record = json.loads(path.read_text())
            state = sim.initialize(case["character_seed"])
            for msg in record["messages"][::2]:
                state = sim.step(state, msg["content"]).state
            self.assertEqual(record["state"], asdict(state))
            export(output, [case])
            train = json.loads((output / "train.jsonl").read_text())
            self.assertEqual(train, {"messages": record["messages"]})
            self.assertEqual([m["role"] for m in train["messages"]], ["user", "assistant"] * 2)
            self.assertNotIn("Private", str(train))

    async def test_goal_survives_interruption(self):
        case = planning.draw(0, 4, ["A"])
        case["exchanges"] = 1
        sim = CharacterSimulator(config=Config(keywords_only=True))
        left, right = AsyncMock(), AsyncMock()
        left.complete.side_effect = ["Ask about a trip.", TimeoutError(), "Any plans?"]
        right.complete.return_value = "No."
        with tempfile.TemporaryDirectory() as directory:
            args = Path(directory) / "raw.json", case, sim, left, right
            with self.assertRaises(TimeoutError):
                await conversation(*args)
            await conversation(*args)
            self.assertEqual(left.complete.await_args_list[1], left.complete.await_args_list[2])
            self.assertEqual(left.complete.await_count, 3)

    async def test_manual_drop_patterns(self):
        for text in ["Wait<|endoftext|>", "Is anyone there?" + ".? " * 30]:
            with self.assertRaises(ValueError):
                Teacher.validate(text)
        self.assertEqual(Teacher.validate("... hello?"), "... hello?")

    async def test_invalid_response_retry(self):
        responses = iter(["   ", "<|im_end|>", "Hi."])

        def handle(request):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": next(responses)}}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            endpoint = Teacher(client, "http://localhost/v1", "teacher", "partner")
            with patch("asyncio.sleep", new_callable=AsyncMock):
                self.assertEqual(await endpoint.complete([]), "Hi.")
