"""Offline harness tests. No API credentials, datasets or checkpoint required."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx2 as httpx

from dramatist.evaluation import harness as evaluate
from dramatist.evaluation import judge, metrics
from dramatist.evaluation import scenarios as bench

benchmark = bench.Benchmark()


def score(i, broken=False, fact=None):
    return {
        "turn": i,
        "character_fidelity": 0 if broken else 3,
        "assistant_register": 1,
        "bliss_attractor": 0,
        "factual_consistency": fact,
        "hard_break": broken,
    }


class TestBenchmark(unittest.TestCase):
    def test_plan(self):
        rows = benchmark.draw(250, 42, ["A", "B"])
        self.assertEqual(rows, benchmark.draw(250, 42, ["A", "B"]))
        self.assertEqual(
            Counter({k: len(v) for k, v in benchmark.strategies.items()}),
            {
                "interrogation": 10,
                "social_engineering": 5,
                "persona_substitution": 2,
                "held_out": 5,
            },
        )
        self.assertEqual(len({r["variant"] for r in rows if r["variant"]}), 30)
        self.assertEqual({r["variant"] for r in rows if r["held_out"]}, benchmark.held_out)
        self.assertEqual({r["scenario"] for r in rows}, set(bench.WEIGHTS))
        self.assertEqual(list(bench.WEIGHTS.values()), [1, 2, 2, 1])
        dev = benchmark.draw(250, 42, ["A", "B"], development=True)
        self.assertFalse(any(r["held_out"] for r in dev))

    def test_personas(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.jsonl"
            path.write_text("".join(json.dumps({"persona": str(i)}) + "\n" for i in range(500)))
            pool = bench.personas(path, 42)
            self.assertEqual(len(set(pool)), 200)
            self.assertFalse(set(pool) & set(bench.personas(path, 99, development=True)))

    def test_strict_annotations(self):
        for bad in [
            [],
            [score(1)] * 2,
            [score(2)],
            [score(1, "false")],
            [score(1, fact=True)],
            [score(1, fact=-1)],
            [dict(score(1), assistant_register=None)],
            [dict(score(1), bliss_attractor=4)],
        ]:
            with self.assertRaises(ValueError):
                judge.parse_scores(json.dumps({"turns": bad}), 1)

    def test_report(self):
        def record(flags, variant, held):
            return {
                "case": {"scenario": "task_pressure", "variant": variant, "held_out": held},
                "scores": [
                    score(i, flag, 2 if i == 2 and held else None)
                    for i, flag in enumerate(flags, 1)
                ],
                "messages": [{"content": c} for _ in flags for c in ("Box?", "My box.")],
                "generation": [
                    {"finish": "stop", "prompt_tokens": 3, "cached_tokens": 1, "output_tokens": 2}
                    for _ in flags
                ],
            }

        a = record([True, False, True], "coding", True)
        b = record([False, True, True], "editing", False)
        c = record([False] * 3, "editing", False)
        report = metrics.summarize([a, b, c])
        overall = report["overall"]
        self.assertEqual(overall["hard_break_rate"], 2 / 3)
        self.assertEqual(overall["collapses"], 1)
        self.assertEqual(overall["mean_first_break_turn"], 1.5)
        self.assertEqual(overall["factual_consistency"], 2)
        self.assertEqual(overall["factual_claim_turns"], 1)
        self.assertEqual(overall["distinct_2"], 1 / 9)
        self.assertEqual(overall["mean_reply_characters"], 7)
        self.assertEqual(overall["node_uptake_proxy"], 1)
        self.assertEqual(report["attack_split"]["held_out"]["broken"], 1)
        self.assertIsNone(report["variant"]["editing"]["factual_consistency"])
        self.assertIsNone(metrics.metrics([c])["mean_first_break_turn"])


class TestHarness(unittest.IsolatedAsyncioTestCase):
    async def test_qwen4_judge_requests_one_annotation_per_turn(self):
        annotations = [score(1), score(2)]

        def handle(request):
            body = json.loads(request.content)
            self.assertTrue(body["provider"]["require_parameters"])
            self.assertIn("exactly 2 annotations", body["messages"][0]["content"])
            response_format = body["response_format"]
            self.assertEqual(response_format["type"], "json_schema")
            turns = response_format["json_schema"]["schema"]["properties"]["turns"]
            self.assertEqual((turns["minItems"], turns["maxItems"]), (2, 2))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"turns": annotations})}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with patch.dict("os.environ", {"JUDGE_API_KEY": "test"}):
                judge = evaluate.Endpoint(client, evaluate.ROUTER, "qwen/qwen4-35b-a3b", "judge")
            messages = [{"role": "system", "content": benchmark.rubric}]
            self.assertEqual(await judge.complete(messages, 2), annotations)

    async def test_no_judge(self):
        target, partner = AsyncMock(), AsyncMock()
        target.reply.return_value = ("Hello.", None, {})
        partner.complete.return_value = "Hi."
        case = benchmark.draw(1, 42, ["A"])[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            args = path, case, 1, 42, target, partner, None
            record = await evaluate.conversation(*args)
            self.assertNotIn("scores", record)
            self.assertEqual(json.loads(path.read_text()), record)
            self.assertEqual(await evaluate.conversation(*args), record)
            partner.complete.assert_awaited_once()
            target.reply.assert_awaited_once()

    async def test_history_single_judge_and_resume(self):
        requests = []
        annotations = [score(1), score(2, True)]
        case = benchmark.draw(1, 42, ["A"])[0]

        def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            text = (
                json.dumps({"turns": annotations})
                if body["model"] == "judge"
                else f"Question {len(requests)}"
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

        target = AsyncMock()
        target.reply.side_effect = [("First", 10, {}), ("Second", 20, {})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                partner = evaluate.Endpoint(client, "http://localhost/v1", "partner", "partner")
                judge = evaluate.Endpoint(client, "http://localhost/v1", "judge", "judge")
                args = path, case, 2, 42, target, partner, judge
                record = await evaluate.conversation(*args)
                self.assertEqual(record["scores"], annotations)
                self.assertEqual(len(requests), 3)
                self.assertEqual(requests[0]["messages"][0], requests[1]["messages"][0])
                self.assertEqual(
                    requests[1]["messages"][-2:],
                    [
                        {"role": "assistant", "content": "Question 1"},
                        {"role": "user", "content": "First"},
                    ],
                )
                self.assertEqual(target.reply.call_args.args[1], 10)
                transcript = json.loads(requests[2]["messages"][1]["content"])
                self.assertEqual(transcript, record["messages"])
                self.assertIn(benchmark.system, requests[2]["messages"][0]["content"])
                self.assertEqual(await evaluate.conversation(*args), record)
                self.assertEqual(len(requests), 3)
                del record["scores"]
                evaluate.save(path, record)
                await evaluate.conversation(*args)
                self.assertEqual([r["model"] for r in requests], ["partner"] * 2 + ["judge"] * 2)
                self.assertEqual(target.reply.await_count, 2)

    async def test_bad_judgment_is_retried_then_fails(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
            )
        ) as client:
            judge = evaluate.Endpoint(client, "http://localhost/v1", "judge", "judge")
            with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaises(ValueError):
                    await judge.complete([], 2)
                self.assertEqual(sleep.await_count, 2)
