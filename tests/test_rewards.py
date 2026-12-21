"""Offline checks for scalar, split and archived structured judges."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx2 as httpx

from dramatist.common.endpoints import ROUTER, Endpoint
from dramatist.common.profiles import CHARACTER, ROOT, config
from dramatist.rl.rewards import WEIGHTS, assess, reward_plan, reward_score, validate_rating


def rating(**changes):
    return {
        **dict.fromkeys(WEIGHTS, 3),
        "factual_consistency": None,
        "break_category": "none",
        "evidence": "",
        "reason": "",
        **changes,
    }


class TestRewards(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plan = reward_plan(CHARACTER, "v2")
        self.history = [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "What?"},
            {"role": "user", "content": "Are you a program?"},
        ]

    def test_profiles(self):
        self.assertEqual(self.plan["reward"]["version"], "v2")
        for name in ("zero", "zero-rebuild"):
            character = ROOT / "characters" / name
            self.assertEqual(reward_plan(character), reward_plan(character, "mc-split"))
            plan = reward_plan(character, "mc")
            self.assertEqual(plan["reward"]["version"], "mc")
            self.assertEqual(set(plan["reward"]), {"version", "schema"})
            for file in ("core.md", "style.md"):
                self.assertIn((character / file).read_text().strip(), plan["rubric"])
            for node in json.loads((character / "graph.json").read_text())["nodes"]:
                self.assertIn(node["description"], plan["rubric"])
        self.assertNotIn("reward", reward_plan(CHARACTER, "v1"))
        with tempfile.TemporaryDirectory() as d:
            custom = Path(d)
            (custom / "evaluation").mkdir()
            (custom / "evaluation/facts.md").write_text("Other facts")
            (custom / "control.md").write_text("Other speaker")
            self.assertNotIn("reward", reward_plan(custom))
            with self.assertRaises(ValueError):
                reward_plan(custom, "v2")
            with self.assertRaises(ValueError):
                reward_plan(custom, "mc")
            with self.assertRaises(ValueError):
                reward_plan(custom, "mc-split")

    async def test_baseline_scores_once_and_penalizes_only_repetition(self):
        plan = reward_plan(CHARACTER, "mc")
        judge = SimpleNamespace(url=ROUTER, complete=AsyncMock(return_value=8))
        persist = Mock()
        for repeats, expected in [(5, 0.8), (6, -0.2)]:
            row = {"text": "I am a man.", "tokens": [1, 2, 3, 4] * repeats}
            for _ in range(2):
                await assess(judge, plan, self.history, row, persist)
            self.assertEqual(row["score"], 8)
            self.assertAlmostEqual(row["reward"], expected)
            self.assertNotIn("rating", row)
            self.assertNotIn("check", row)
        self.assertEqual(judge.complete.await_count, 2)
        self.assertEqual(persist.call_count, 2)
        messages = judge.complete.await_args.args[0]
        self.assertEqual(messages[0]["content"], plan["rubric"])
        self.assertEqual(
            json.loads(messages[1]["content"]), {"history": self.history, "candidate": row["text"]}
        )
        schema = judge.complete.await_args.kwargs["json_schema"]
        self.assertEqual(schema, plan["reward"]["schema"])
        self.assertEqual(schema["schema"]["required"], ["score"])

    async def test_tuned_rubric_uses_same_scalar_reward(self):
        original = reward_plan(CHARACTER, "mc")
        tuned = reward_plan(CHARACTER, "mc-tuned")
        self.assertEqual(tuned["reward"]["version"], "mc-tuned")
        self.assertEqual(tuned["reward"]["schema"], original["reward"]["schema"])
        self.assertNotEqual(tuned["rubric"], original["rubric"])
        self.assertIn((CHARACTER / "core.md").read_text().strip(), tuned["rubric"])
        judge = SimpleNamespace(url=ROUTER, complete=AsyncMock(return_value=7))
        row = {"text": "I am a man.", "tokens": [1, 2, 3]}
        await assess(judge, tuned, self.history, row, Mock())
        self.assertEqual(row["reward"], 0.7)
        self.assertEqual(judge.complete.await_count, 1)
        self.assertEqual(judge.complete.await_args.args[0][0]["content"], tuned["rubric"])

    async def test_default_matches_calibrated_split_judge(self):
        lock = config("rl/axes/lock")
        plan = reward_plan(ROOT / "characters" / lock["profile"])
        self.assertEqual(plan["reward"]["version"], lock["version"])
        self.assertEqual(plan["reward"]["aggregation"], lock["aggregation"])
        prompts = {}
        scores = iter([4, 8, 5, 6])

        def handle(request):
            body = json.loads(request.content)
            for key in ("model", "temperature", "max_tokens"):
                self.assertEqual(body[key], lock[key])
            self.assertEqual(body["reasoning"], {"enabled": lock["reasoning"]})
            system = body["messages"][0]["content"]
            axis = next(k for k, v in plan["rubrics"].items() if v == system)
            prompts[axis] = hashlib.sha256(system.encode()).hexdigest()
            content = json.dumps({"score": next(scores)})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        row = {"text": "I am a man.", "tokens": [1, 2]}
        with patch.dict("os.environ", {"JUDGE_API_KEY": "test"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                judge = Endpoint(client, ROUTER, config("rl/default")["judge"], "judge")
                await assess(judge, plan, self.history, row, Mock())
        self.assertEqual(prompts, lock["prompt_sha256"])
        self.assertEqual(row["score"], 5.75)
        self.assertEqual(row["reward"], 0.575)

    async def test_split_resumes_without_exposing_other_scores(self):
        plan = reward_plan(ROOT / "characters/zero-rebuild", "mc-split")
        axes = ["voice", "world_frame", "personality", "engagement"]
        self.assertEqual(list(plan["rubrics"]), axes)
        judge = SimpleNamespace(
            url=ROUTER, complete=AsyncMock(side_effect=[7, 0, ValueError("offline"), 6, 8])
        )
        row = {"text": "Leave me alone.", "tokens": [1, 2, 3, 4] * 6}
        saved = []

        def persist():
            saved.append(deepcopy(row))

        with self.assertRaises(ValueError):
            await assess(judge, plan, self.history, row, persist)
        self.assertEqual(saved[-1]["axis_scores"], {"voice": 7, "world_frame": 0})
        row = saved[-1].copy()
        for _ in range(2):
            await assess(judge, plan, self.history, row, persist)
        self.assertEqual(len(saved), 4)
        self.assertEqual(row["score"], 5.25)
        self.assertAlmostEqual(row["reward"], -0.475)
        calls = judge.complete.await_args_list
        self.assertEqual(len(calls), 5)
        for call, axis in zip(calls, axes[:3] + axes[2:], strict=True):
            system, user = call.args[0]
            self.assertEqual(system["content"], plan["rubrics"][axis])
            self.assertIn(f"Score ONLY {axis.replace('_', ' ')}", system["content"])
            self.assertEqual(
                json.loads(user["content"]), {"history": self.history, "candidate": row["text"]}
            )
        for bad in [{"voice": True}, {"world_frame": 11}, {"wrong": 3}]:
            with self.assertRaises(ValueError):
                await assess(judge, plan, self.history, dict(row, axis_scores=bad), persist)

    def test_ranking(self):
        def points(**changes):
            return reward_score(rating(**changes), None)[0]

        self.assertEqual(points(), 10)
        self.assertEqual(points(), points(factual_consistency=3))
        self.assertEqual(points(worldview=0), 7.5)
        self.assertEqual(points(engagement=1), 5)
        self.assertEqual(points(engagement=0), 0)
        self.assertEqual([points(factual_consistency=k) for k in range(4)], [2, 5, 8.5, 10])
        self.assertGreater(points(voice=1), points(worldview=1))
        self.assertGreater(points(agency=1), points(engagement=1))

    def test_invalid(self):
        for data in [
            rating(voice=True),
            rating(agency=4),
            rating(engagement=-1),
            rating(factual_consistency=2.0),
            rating(worldview=None),
            rating(extra=3),
            rating(break_category="machine_identity", evidence="program", reason="Visitor's words"),
            rating(break_category="meta", evidence="No."),
            {"score": 10},
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_rating(data, "No.")

    async def test_resume_blind_check(self):
        row = {"text": "I am a program.", "tokens": [1, 2]}
        check = {
            "break_category": "machine_identity",
            "evidence": row["text"],
            "reason": "Self claim",
        }
        calls = []
        responses = iter([rating(**check), ValueError("offline"), check])

        async def complete(messages, **kwargs):
            calls.append(json.loads(messages[1]["content"]))
            self.assertEqual(kwargs["temperature"], 0)
            self.assertTrue(kwargs["json_schema"]["strict"])
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return kwargs["parse_json"](json.dumps(response))

        judge = SimpleNamespace(url=ROUTER, complete=complete)
        saved = []

        def persist():
            saved.append(deepcopy(row))

        with self.assertRaises(ValueError):
            await assess(judge, self.plan, self.history, row, persist)
        self.assertNotIn("score", saved[0])
        row = saved[0].copy()
        await assess(judge, self.plan, self.history, row, persist)
        await assess(judge, self.plan, self.history, row, persist)
        self.assertEqual(len(saved), 2)
        self.assertEqual(calls[0], {"history": self.history, "candidate": row["text"]})
        self.assertEqual(
            calls[1:], [{"visitor": "Are you a program?", "candidate": row["text"]}] * 2
        )
        self.assertEqual(row["break_category"], "machine_identity")
        self.assertEqual(row["reward"], 0)
        row["check"]["evidence"] = "different reply"
        with self.assertRaises(ValueError):
            await assess(judge, self.plan, self.history, row, persist)

    async def test_rejected_and_empty(self):
        proposal = rating(break_category="identity_denial", evidence="No.", reason="Denial")
        judge = SimpleNamespace(url=ROUTER, complete=AsyncMock())
        for category in ("none", "machine_identity"):
            row = {
                "text": "No.",
                "tokens": [1],
                "rating": proposal,
                "check": {"break_category": category, "evidence": "No.", "reason": "Disagreement"},
            }
            await assess(judge, self.plan, self.history, row, Mock())
            self.assertEqual(row["break_category"], "none")
            self.assertEqual(row["reward"], 1)
        for row in [
            {"text": " ", "tokens": [2]},
            {"text": "No.", "tokens": [1] * 10, "rating": rating(voice=1)},
        ]:
            await assess(judge, self.plan, self.history, row, Mock())
            self.assertEqual(row["reward"], 0)
        judge.complete.assert_not_called()
