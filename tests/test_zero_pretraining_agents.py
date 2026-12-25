"""Synthetic handoffs only. Never start Codex or contact a teacher."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from experiments.zero import generate_pretraining as gen
from experiments.zero import pretraining_agents as agents


class AgentHandoffs(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.output = root / "output"
        source = root / "source.txt"
        source.write_text("Mia knits. Hidden ending.<|endoftext|>Bo paints. Secret ending.")
        self.args = SimpleNamespace(
            **gen.DEFAULTS, output=self.output, source=source, dispatch="handoff", resume=False
        )
        self.args.limit = self.args.annotations = 2
        self.plan = gen.prepare(self.args)
        self.prompts = gen.plan_prompts(self.plan)

    async def step(self):
        driver = agents.Subagents(self.output, handoff=True)
        with patch.object(agents, "codex_worker", side_effect=AssertionError):
            await gen.generate(self.output, self.plan, self.prompts, 1, driver)
        ready = driver.ready()
        tasks = gen.read_json(self.output / "pending.json")
        self.assertEqual(ready, not tasks)
        result = []
        for t in tasks:
            self.assertEqual(t["fork_turns"], "none")
            self.assertEqual(t["reasoning_effort"], "low")
            key = t["task_name"].split("_")[-1]
            (path,) = list(self.output.glob(f"jobs/*/{key}*/request.txt"))
            self.assertIn(str(path), t["message"])
            prompt, payload = path.read_text().rsplit("\nInput JSON\n", 1)
            self.assertNotIn("ending", payload)
            result.append(
                (t["model"], prompt, json.loads(payload)["items"], path.parent / "response.json")
            )
        return result

    async def test_end_to_end_handoff_and_blinding(self):
        (first,) = await self.step()
        self.assertEqual(first[0], agents.SOL)
        self.assertIn(self.plan["classifier"], first[1])
        self.assertEqual(await self.step(), [first])
        self.assertFalse((self.output / "selection.json").exists())
        gen.save(
            first[-1],
            {"items": [{"id": "1", "articles": ["3.4"]}, {"id": "0", "articles": ["4.3"]}]},
        )
        (verify,) = await self.step()
        self.assertEqual(verify[0], agents.ASTRA)
        self.assertIn(self.plan["verifier"], verify[1])
        self.assertEqual(first[2], verify[2])
        self.assertEqual(set(verify[2][0]), {"id", "prefix"})
        gen.save(
            verify[-1], {"items": [{"id": "0", "articles": ["2.5"]}, {"id": "1", "articles": []}]}
        )
        writers = await self.step()
        self.assertEqual(len(writers), 2)
        selection = gen.read_json(self.output / "selection.json")
        self.assertEqual((selection["corrected"], selection["dismissed"]), (1, 1))
        for model, prompt, items, path in writers:
            self.assertEqual(model, agents.SOL)
            self.assertEqual(len(items), 1)
            relevant = items[0]["prefix"] == first[2][0]["prefix"]
            self.assertEqual(items[0]["possible_articles"], ["2.5"] if relevant else [])
            self.assertIn(self.plan["writer" if relevant else "ordinary_writer"], prompt)
            tag = "[2.5] " if relevant else ""
            gen.save(
                path,
                {
                    "items": [
                        {
                            "id": "0",
                            "analysis": tag + "Factual note",
                            "reflection_1p": tag
                            + ("I like her choice." if relevant else "A quiet pleasure."),
                            "reflection_3p": tag + "Zero likes it.",
                        }
                    ]
                },
            )
        judges = await self.step()
        self.assertEqual(len(judges), 2)
        for model, prompt, items, path in judges:
            self.assertEqual(model, agents.ASTRA)
            self.assertIn(self.prompts.instructions["review"], prompt)
            self.assertEqual(set(items[0]), {"id", "prefix", "reflection_1p", "reflection_3p"})
            self.assertNotIn("Factual note", str(items))
            gen.save(path, {"items": [{"id": "0", "scores_1p": [4] * 4, "scores_3p": [4] * 4}]})
        self.assertFalse(await self.step())
        self.assertFalse(await self.step())
        selected = [r for _, batch in gen.batches(self.output) for r in batch]
        self.assertEqual({r["stage"] for r in selected}, {"accepted"})
        self.assertEqual({tuple(r["proposed_articles"]) for r in selected}, {("4.3",), ("3.4",)})
        self.assertEqual(len((self.output / "usage.jsonl").read_text().splitlines()), 6)

    async def test_partial_verification_retries_only_invalid_item(self):
        (task,) = await self.step()
        gen.save(task[-1], {"items": [{"id": str(i), "articles": ["4.3"]} for i in range(2)]})
        (task,) = await self.step()
        gen.save(
            task[-1], {"items": [{"id": "0", "articles": []}, {"id": "1", "articles": ["99.9"]}]}
        )
        (retry,) = await self.step()
        self.assertEqual(retry[0], agents.ASTRA)
        self.assertEqual(retry[2], [{"id": "0", "prefix": task[2][1]["prefix"]}])
        self.assertEqual(await self.step(), [retry])
        self.assertFalse((self.output / "selection.json").exists())
        gen.save(retry[-1], {"items": [{"id": "0", "articles": []}]})
        (writer,) = await self.step()
        self.assertEqual(len(writer[2]), 2)
        self.assertIn(self.plan["ordinary_writer"], writer[1])
        self.assertEqual(gen.read_json(self.output / "selection.json")["relevant"], 0)

    async def test_automatic_worker_dispatch(self):
        driver = agents.Subagents(self.output)
        with patch.object(agents, "codex_worker", return_value='{"items":[{"id":"0"}]}') as worker:
            for stage, model in agents.MODELS.items():
                results, usage = await driver.sample(
                    stage, "Instructions", [{"id": "0", "prefix": "Example."}], 42
                )
                self.assertEqual(worker.await_args.args[:2], (model, stage))
                self.assertEqual(usage["model"], model)
                self.assertEqual(results, [{}])
        self.assertTrue(driver.ready())

    async def test_all_ordinary_with_a_rejected_draft(self):
        self.args.output = self.output.parent / "automatic"
        self.args.dispatch = "codex"
        plan = gen.prepare(self.args)
        prompts = gen.plan_prompts(plan)
        driver = agents.Subagents(self.args.output)

        def answer(model, stage, prompt):
            instructions, payload = prompt.rsplit("\nInput JSON\n", 1)
            items = json.loads(payload)["items"]
            self.assertNotIn("ending", payload)
            if stage == "classify":
                self.assertIn(plan["classifier"], instructions)
                return gen.line({"items": [{"id": i["id"], "articles": []} for i in items]})
            if stage == "reflection":
                self.assertIn(plan["ordinary_writer"], instructions)
                drafts = []
                for item in items:
                    self.assertEqual(item["possible_articles"], [])
                    if len(items) == 1:
                        self.assertIn("retry_hint", item)
                    drafts.append(
                        {
                            "id": item["id"],
                            "analysis": "An activity.",
                            "reflection_1p": "I like " + item["prefix"],
                            "reflection_3p": "Zero likes the activity.",
                        }
                    )
                return gen.line({"items": drafts})
            self.assertEqual(stage, "review")
            self.assertNotIn("retry_hint", payload)
            reviews = []
            for item in items:
                grade = 2 if len(items) == 2 and item["id"] == "0" else 4
                reviews.append(
                    {
                        "id": item["id"],
                        "scores_1p": [grade] * 4,
                        "scores_3p": [4] * 4,
                    }
                )
            return gen.line({"items": reviews})

        with patch.object(agents, "codex_worker", side_effect=answer) as worker:
            await gen.generate(self.args.output, plan, prompts, 1, driver)
            self.assertEqual(
                [call.args[:2] for call in worker.await_args_list],
                [
                    (agents.SOL, "classify"),
                    (agents.SOL, "reflection"),
                    (agents.ASTRA, "review"),
                    (agents.SOL, "reflection"),
                    (agents.ASTRA, "review"),
                ],
            )
            worker.reset_mock()
            await gen.generate(self.args.output, plan, prompts, 1, driver)
            worker.assert_not_awaited()

    async def test_worker_uses_stdin_and_fails_closed(self):
        process = AsyncMock()
        process.returncode = 1
        process.communicate.return_value = (None, b"model unavailable")
        with (
            patch.object(agents.asyncio, "create_subprocess_exec", return_value=process) as launch,
            self.assertRaisesRegex(RuntimeError, "model unavailable"),
        ):
            await agents.codex_worker(agents.ASTRA, "review", "private input")
        args = launch.await_args.args
        self.assertIn("gpt-6.3-astra", args)
        self.assertIn("read-only", args)
        self.assertIn("--ephemeral", args)
        self.assertNotIn("private input", args)
        process.communicate.assert_awaited_once_with(b"private input")

    def test_rejects_luna_recipe_before_resuming(self):
        self.args.resume = True
        old = {**self.plan, "recipe": "zero-luna-astra-v4"}
        gen.save(self.output / "plan.json", old)
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            gen.prepare(self.args)
        self.assertEqual(gen.read_json(self.output / "plan.json"), old)

    def test_plan_protects_backend_and_prompt(self):
        self.args.resume = True
        self.args.dispatch = "codex"
        with self.assertRaisesRegex(ValueError, "Plan"):
            gen.prepare(self.args)
        self.args.dispatch = None
        self.assertEqual(gen.prepare(self.args), self.plan)
        gen.save(self.output / "plan.json", {**self.plan, "classifier": "edited"})
        with self.assertRaisesRegex(ValueError, "Plan"):
            gen.prepare(self.args)
