"""Offline generation through real Pydantic AI, including tools and structured actions."""

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2 as httpx

from dramatist.cli.train import parse_args
from dramatist.common.endpoints import ROUTER
from dramatist.common.profiles import CHARACTER, read_json
from dramatist.common.records import matches, record_path, save
from dramatist.data import generation, planning
from dramatist.data.export import export
from dramatist.data.filtering import run as filter_run
from dramatist.simulation.character import CharacterSimulator, Config
from dramatist.simulation.environment import Environment
from dramatist.simulation.extensions import entrypoint, load_extension


def tool_response(name, arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-" + name,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def completion(body, message):
    return httpx.Response(
        200,
        json={
            "id": "gen-123",
            "created": 12345,
            "provider": "mock",
            "model": body["model"],
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    "message": message,
                }
            ],
        },
    )


@patch.dict("os.environ", PYDANTIC_AI_NO_BANNER="1", PYDANTIC_AI_NO_VERSION_CHECK="1")
class TestEpisodes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        # Exercise optional tools on a temporary copy of Zero's three required files.
        self.character = folder / "zero"
        self.character.mkdir()
        for name in ("core.md", "style.md", "graph.json"):
            shutil.copyfile(CHARACTER / name, self.character / name)
        (self.character / "harness.py").write_text("""
from typing import Literal

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext

from dramatist.simulation.harness import CharacterContext


class Reply(BaseModel):
    speech: str
    action: Literal["reply", "stop"]


def keywords(ctx: RunContext[CharacterContext]) -> list[str]:
    return ctx.deps.turn.keywords


def create_agent():
    return Agent(deps_type=CharacterContext, tools=[keywords], output_type=Reply)
""")
        self.partner = folder / "environment"
        self.partner.mkdir()
        save(
            self.partner / "partner.json",
            {
                "type": "environment",
                "max_turns": 3,
                "scenarios": ["box", "world"],
            },
        )
        (self.partner / "environment.py").write_text("""
import json


async def observe(*, scenario, seed, state, action):
    if action is None:
        state["turns"] = 0
    else:
        state["turns"] += 1
        if json.loads(action)["action"] == "stop":
            return None
    return {"topic": scenario, "turn": state["turns"] + 1}
""")
        self.args = SimpleNamespace(
            output=folder,
            seed=60704,
            conversations=2,
            concurrency=2,
            character=self.character,
            character_model="test-model",
            character_url="http://localhost/v1",
            partner_profile=self.partner,
            personas=None,
            partner=None,
        )
        self.config = Config.load(character=self.character, keywords_only=True)

    def plan(self):
        plan = planning.plan(self.args, self.config)
        save(self.args.output / "plan.json", plan)
        return plan

    def run_generation(self, plan, handle):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        with patch.object(generation, "httpx") as transport:
            transport.AsyncClient.return_value = client
            asyncio.run(generation.run(self.args, plan["cases"], self.config))
        export(self.args.output, plan["cases"])

    def test_agent_tools_environment_and_sft_data(self):
        plan = self.plan()
        self.assertNotIn("partner_model", plan["cases"][0])
        self.assertNotIn("pool_size", plan)
        self.assertIn("harness.py", plan["character_sha256"])
        self.assertIn("environment.py", plan["partner_sha256"])
        requests = []

        def respond(request):
            self.assertEqual(str(request.url), "http://localhost/v1/chat/completions")
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(body["model"], "test-model")
            messages = body["messages"]
            self.assertIn("Zero will do.", messages[0]["content"])
            self.assertIn("Speak English only.", messages[0]["content"])
            if messages[-1]["role"] == "user":
                self.assertNotIn("tool", [m["role"] for m in messages])
                return completion(body, tool_response("keywords", {}))
            self.assertEqual(messages[-1]["role"], "tool")
            stop = "world" in json.loads(messages[-1]["content"])
            output = next(
                t["function"]["name"] for t in body["tools"] if t["function"]["name"] != "keywords"
            )
            return completion(
                body,
                tool_response(
                    output,
                    {
                        "speech": "No." if stop else "White plastic.",
                        "action": "stop" if stop else "reply",
                    },
                ),
            )

        self.run_generation(plan, respond)
        self.assertEqual(len(requests), 8)
        self.run_generation(plan, lambda request: self.fail("Resumed a complete case"))
        output = self.args.output
        first, second = [read_json(record_path(output, case)) for case in plan["cases"]]
        self.assertEqual(first["partner_state"], {"turns": 3})
        self.assertEqual(second["partner_state"], {"turns": 1})
        self.assertTrue(first["done"] and second["done"])
        self.assertEqual(json.loads(first["messages"][4]["content"])["turn"], 3)
        report = filter_run(output)
        self.assertEqual(report["passed"], 2)
        self.assertIsNone(report["marker_model"])
        data = output / "filtered/train.jsonl"
        self.assertEqual(data.read_bytes(), (output / "train.jsonl").read_bytes())
        for private in ["keywords", "tool_calls", "partner_state", "Zero will do."]:
            self.assertNotIn(private, data.read_text())
        for modal in (False, True):
            _, path = parse_args(
                ["--data", str(data), "--character", str(self.character)], modal=modal
            )
            self.assertEqual(path, data)

    def test_three_file_character_and_missing_graph(self):
        (self.character / "harness.py").unlink()
        graph = read_json(self.character / "graph.json")
        graph["nodes"] = graph["nodes"][:2]
        graph["edges"] = [[node["id"] for node in graph["nodes"]]]
        save(self.character / "graph.json", graph)
        self.config = Config.load(character=self.character, keywords_only=True)
        self.assertEqual(self.config.initial_nodes, 2)
        plan = self.plan()
        self.assertNotIn("harness", plan)

        def answer(request):
            body = json.loads(request.content)
            return completion(body, {"role": "assistant", "content": '{"action":"reply"}'})

        self.run_generation(plan, answer)
        self.assertEqual(filter_run(self.args.output)["passed"], 2)
        data = self.args.output / "filtered/train.jsonl"
        _, path = parse_args(["--data", str(data), "--character", str(self.character)])
        self.assertEqual(path, data)
        (self.character / "graph.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.plan()

    def test_planning_does_not_execute_extensions_and_resume_detects_edits(self):
        plan = self.plan()
        for filename in (self.character / "harness.py", self.partner / "environment.py"):
            with self.subTest(filename=filename):
                original = filename.read_text()
                filename.write_text('raise AssertionError("executed")')
                self.assertFalse(matches(plan, self.plan()))
                filename.write_text(original)

    def test_recover_pending_input_and_final_action(self):
        case = self.plan()["cases"][0]
        case["exchanges"] = 1
        path = record_path(self.args.output, case)
        sim = CharacterSimulator(self.character, self.config)
        teacher = AsyncMock()
        teacher.complete.side_effect = [TimeoutError(), "approved"]
        observe = AsyncMock(side_effect=["Hello", TimeoutError(), "unused"])
        source = Environment(observe)

        def resume():
            asyncio.run(generation.episode(path, case, sim, source, teacher))

        with self.assertRaises(TimeoutError):
            resume()
        self.assertEqual(read_json(path)["state"]["turn"], 0)
        with self.assertRaises(TimeoutError):
            resume()
        self.assertEqual(read_json(path)["state"]["turn"], 1)
        with self.assertRaises(ValueError):
            export(self.args.output, [case])
        resume()
        resume()
        self.assertEqual(teacher.complete.await_count, 2)
        self.assertEqual(
            [c.kwargs["action"] for c in observe.await_args_list], [None, "approved", "approved"]
        )
        self.assertTrue(read_json(path)["done"])

    def test_private_agent_state_is_transactional_across_restart(self):
        from pydantic_ai import Agent, RunContext

        from dramatist.simulation.harness import CharacterContext

        def create():
            agent = Agent(deps_type=CharacterContext)

            @agent.instructions
            def remember(ctx: RunContext[CharacterContext]) -> str:
                state = ctx.deps.state
                state["visits"] = state.get("visits", 0) + 1
                return f"Private visit {state['visits']}"

            return agent

        case = self.plan()["cases"][0]
        path = record_path(self.args.output, case)
        sim = CharacterSimulator(self.character, self.config)
        source = Environment(AsyncMock(side_effect=["first", "second", None]))
        visits = []

        def respond(request):
            body = json.loads(request.content)
            visits.append(" ".join(m["content"] for m in body["messages"] if m["role"] == "system"))
            response = completion(body, {"role": "assistant", "content": "Welcome"})
            if len(visits) == 2:
                truncated = response.json()
                truncated["choices"][0]["finish_reason"] = "length"
                return httpx.Response(200, json=truncated)
            return response

        async def resume():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                teacher = generation.Teacher(client, self.args.character_url, "local", "character")
                await generation.episode(path, case, sim, source, teacher, create)

        with self.assertRaisesRegex(ValueError, "Incomplete agent response"):
            asyncio.run(resume())
        self.assertEqual(read_json(path)["agent_state"], {"visits": 1})
        asyncio.run(resume())
        self.assertEqual(read_json(path)["agent_state"], {"visits": 2})
        self.assertIn("Private visit 1", visits[0])
        self.assertIn("Private visit 2", visits[1])
        self.assertEqual(visits[1], visits[2])
        export(self.args.output, [case])
        self.assertNotIn("Private", (self.args.output / "train.jsonl").read_text())

    @patch.dict("os.environ", CHARACTER_API_KEY="test")
    def test_package_harness_and_persona_with_openrouter(self):
        (self.character / "harness.py").unlink()
        package = self.character / "harness"
        package.mkdir()
        (package / "tools.py").write_text('INSTRUCTION = "Stay in character."')
        (package / "__init__.py").write_text(
            "from pydantic_ai import Agent\nfrom .tools import INSTRUCTION\n"
            "def create_agent():\n    return Agent(instructions=INSTRUCTION)\n"
        )
        create = load_extension(entrypoint(self.character, "harness"), "create_agent")
        sim = CharacterSimulator(self.character, self.config)
        case = planning.draw(0, 42, ["private persona"])
        case["exchanges"] = 1
        source = generation.partner.Persona(AsyncMock())
        source.teacher.complete.side_effect = ["private goal", "Hello"]
        path = record_path(self.args.output, case)

        def respond(request):
            body = json.loads(request.content)
            self.assertIn("Stay in character.", str(body["messages"]))
            self.assertIn("Zero will do.", str(body["messages"]))
            self.assertNotIn("private goal", str(body["messages"]))
            self.assertNotIn("private persona", str(body["messages"]))
            self.assertEqual(body["reasoning"], {"enabled": False})
            return completion(body, {"role": "assistant", "content": "Hi!"})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                teacher = generation.Teacher(client, ROUTER, "qwen/qwen3-32b", "character")
                await generation.episode(path, case, sim, source, teacher, create)

        asyncio.run(run())
        self.assertEqual(read_json(path)["messages"][-1]["content"], "Hi!")
