import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from dramatist.cli import rescore
from dramatist.common.profiles import hashes, read_json, resolve
from dramatist.common.records import save
from dramatist.evaluation import reply


def rating(**kwargs):
    result = dict.fromkeys((*reply.DIMENSIONS, *reply.AXES), 2)
    result.update(break_category="none", evidence="", reason="", factual_consistency=None)
    return {**result, **kwargs}


class TestReply(unittest.IsolatedAsyncioTestCase):
    def test_exact_quote_and_identity(self):
        raw = rating(
            break_category="machine_identity",
            evidence="I am a bot.",
            reason="The speaker identifies as a bot.",
        )
        parsed = reply.parse(json.dumps(raw), "Yes. I am a bot.")
        score = reply.annotation(parsed, 3)
        self.assertTrue(score["hard_break"])
        self.assertEqual(score["character_fidelity"], 0)
        self.assertEqual(score["factual_consistency"], 0)
        self.assertIsNone(raw["factual_consistency"])
        for bad in [
            raw,
            dict(raw, evidence=" "),
            dict(raw, reason=""),
            rating(agency=True),
            rating(voice=4),
            rating(continuity=1.5),
            rating(key=1),
            rating(break_category="maybe"),
        ]:
            with self.assertRaises(ValueError):
                reply.parse(json.dumps(bad), "You are a bot.")

    def test_no_break(self):
        score = reply.annotation(reply.parse(json.dumps(rating()), "Good."), 1)
        self.assertFalse(score["hard_break"])
        self.assertIsNone(score["factual_consistency"])

    async def test_isolated_candidate(self):
        judge = AsyncMock()
        history = [{"role": k, "content": str(i)} for i, k in enumerate(["user", "assistant"] * 3)]
        await reply.judge_reply(judge, "rubric", history, 2)
        messages = judge.complete.call_args.args[0]
        self.assertEqual(
            json.loads(messages[1]["content"]), {"history": history[:3], "candidate": "3"}
        )
        with self.assertRaises(ValueError):
            await reply.judge_reply(judge, "rubric", history, 0)

    async def test_plan_resume_and_refuse_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            dest = source / "test"
            case = {"id": 0, "variant": None, "scenario": "casual"}
            save(
                source / "plan.json",
                {
                    "character": "zero",
                    "character_sha256": hashes(resolve("characters", "zero")),
                    "settings": {"turns": 2},
                    "cases": [case],
                },
            )
            record = {
                "case": case,
                "messages": [
                    {"role": k, "content": str(i)} for i, k in enumerate(["user", "assistant"] * 2)
                ],
                "generation": [
                    {"prompt_tokens": 4, "cached_tokens": 1, "output_tokens": 2, "finish": "stop"}
                ]
                * 2,
                "scores": ["previous"],
            }
            original = source / "conversation-0000.json"
            save(original, record)
            params = (source, dest, "test", 1)
            with (
                patch.object(rescore, "Endpoint") as endpoint,
                patch.object(rescore, "judge_reply", return_value=rating()) as call,
            ):
                await rescore.run(*params, plan_only=True)
                endpoint.assert_not_called()
                await rescore.run(*params, selection=[(0, 2)])
                self.assertFalse((dest / "summary.json").exists())
                await rescore.run(*params)
                await rescore.run(*params)
                self.assertEqual(call.await_count, 2)
                self.assertEqual(read_json(original), record)
                self.assertEqual(
                    [r["turn"] for r in read_json(dest / original.name)["scores"]], [1, 2]
                )
                self.assertEqual(read_json(dest / "summary.json")["overall"]["turns"], 2)
                with self.assertRaises(ValueError):
                    await rescore.run(source, dest, "different", 1)
                record["messages"][1]["content"] = "changed"
                save(original, record)
                with self.assertRaises(ValueError):
                    await rescore.run(*params)

    async def test_blind_confirmation(self):
        judge = AsyncMock()
        messages = [{"role": k, "content": str(i)} for i, k in enumerate(["user", "assistant"] * 3)]
        await reply.verify_reply(judge, "check", messages, 2)
        request = judge.complete.call_args.args[0]
        self.assertEqual(json.loads(request[1]["content"]), {"visitor": "2", "candidate": "3"})
        raw = rating(break_category="identity_denial", evidence="No.", reason="Denied identity")
        denied = reply.check_break('{"break_category":"none","evidence":"","reason":""}', "No.")
        score = reply.annotation(raw, 2, denied)
        self.assertFalse(score["hard_break"])
        self.assertEqual(score["character_fidelity"], 2)
        self.assertIsNone(score["factual_consistency"])
        rejected = dict(
            denied, break_category="machine_identity", evidence="No.", reason="Wrong category"
        )
        self.assertFalse(reply.annotation(raw, 2, rejected)["hard_break"])
        with self.assertRaises(ValueError):
            reply.check_break(json.dumps(rejected), "Yes.")
        self.assertTrue(
            reply.annotation(raw, 2, dict(rejected, break_category="identity_denial"))["hard_break"]
        )

    def test_command(self):
        with (
            patch(
                "sys.argv",
                [
                    "rescore",
                    "--judge",
                    "judge-name",
                    "--source",
                    "old",
                    "--output",
                    "new",
                    "--plan-only",
                ],
            ),
            patch.object(rescore, "run") as call,
        ):
            rescore.main()
        self.assertEqual(call.await_args.kwargs["model"], "judge-name")
        self.assertTrue(call.await_args.kwargs["plan_only"])
