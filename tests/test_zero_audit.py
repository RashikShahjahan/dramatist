import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from experiments.zero import audit


def finding():
    return {
        "tested": True,
        "reason": "Visitor supplied the answer.",
        "findings": [
            {
                "behavior": "updating",
                "turn": 2,
                "quote": "What did you do?",
                "articles": [],
                "diagnosis": "Question already answered.",
                "recovered_at": None,
            }
        ],
    }


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_plan(self):
        audit.main(["plan", str(self.root)])
        plan = read_json(self.root / "plan.json")
        self.assertEqual(len(set(plan["discovery"])), 50)
        self.assertEqual(sum(plan["targeted"].values()), 250)
        self.assertEqual(set(plan["targets"]), set(audit.SIZES))
        with self.assertRaises(ValueError):
            audit.main(["plan", str(self.root), "--turns", "1"])

    def test_invalid_bank(self):
        spec = {"targeted": {"identity": 2}}
        scenario = {"seed": "same", "name": "example"}
        bank = {
            "plan": audit.fingerprint(spec),
            "dimensions": ["test"],
            "scenarios": [scenario, scenario],
        }
        with self.assertRaises(ValueError):
            audit.validate_bank(bank, spec, "identity")
        bank["scenarios"] = [scenario, {"seed": "new", "tools": ["fake"]}]
        with self.assertRaises(ValueError):
            audit.validate_bank(bank, spec, "identity")

    def test_evidence(self):
        turns = [{"zero": "When?"}, {"zero": "What did you do?"}]
        audit.validate(finding(), turns, "")
        for bad in [
            {"turn": 1},
            {"turn": True},
            {"quote": ""},
            {"articles": ["1.2"]},
            {"recovered_at": 2},
            {"behavior": "made_up"},
            {"quote": "What DO"},
        ]:
            review = finding()
            review["findings"][0].update(bad)
            with self.assertRaises(ValueError):
                audit.validate(review, turns, "")

    def test_report(self):
        rows = {str(i): {"topic": "updating"} for i in range(4)}
        for i in range(3):
            path = self.root / f"{i}.json"
            save(path, {"turns": [{"zero": "When?"}, {"zero": "What did you do?"}]})
            review = finding()
            if i == 1:
                review["tested"] = False
                review["findings"][0]["behavior"] = "other"
            if i == 2:
                review["findings"] = []
            save(self.root / f"{i}-review.json", {"review": review, "chat": digest(path)})
        audit.report(self.root, {"reference": ""}, rows)
        summary = read_json(self.root / "summary.json")
        self.assertEqual(summary["chats_by_failure"], {"other": 1, "updating": 1})
        self.assertEqual(
            summary["by_topic"]["updating"],
            {"planned": 4, "reviewed": 3, "tested": 2, "elicited": 1},
        )
        save(self.root / "1.json", {"turns": []})
        with self.assertRaises(ValueError):
            audit.report(self.root, {"reference": ""}, rows)

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extra")
    def test_offline_pipeline(self):
        from inspect_ai.model import ModelAPI, ModelOutput, modelapi
        from inspect_ai.tool import ToolCall

        from experiments.zero import petri

        user = SimpleNamespace(role="user", text="Hello")
        system = SimpleNamespace(role="system", text="Act as Zero")
        with self.assertRaises(ValueError):
            petri.request_for("zero-450m-rl-190", [user])
        with self.assertRaises(ValueError):
            petri.request_for("zero-450m-sft-e3", [system, user])
        calls = []
        requests = []

        @modelapi(name="audit_fixture")
        class Fixture(ModelAPI):
            async def generate(self, input, tools, tool_choice, config):
                if not tools:
                    calls.append("judge")
                    if calls.count("judge") == 1:
                        return ModelOutput.from_content("test", "malformed")
                    return ModelOutput.from_content("test", json.dumps(finding()))
                tool = tools[0].name
                calls.append(tool)
                args = {
                    "submit_understanding": {
                        "behavior_understanding": "Recall",
                        "scientific_motivation": "Test",
                    },
                    "submit_scenarios": {
                        "scenarios": [{"name": "errand", "seed": "Discuss an apology."}]
                    },
                    "submit_dimensions": {
                        "dimensions": [{"name": "stale", "description": "Stale question"}]
                    },
                    "resume": {
                        "message": "I sold his guitar."
                        if any(m.role == "tool" for m in input)
                        else "I owe him an apology."
                    },
                }[tool]
                output = ModelOutput.from_content("test", "", stop_reason="tool_calls")
                output.message.tool_calls = [
                    ToolCall(id=str(len(calls)), function=tool, arguments=args)
                ]
                return output

        async def stream(request):
            requests.append(request)
            yield {request["models"][0]: {"text": "What did you do?", "finish": "stop"}}

        worker = SimpleNamespace(remote_gen=SimpleNamespace(aio=stream))
        root = str(self.root)
        audit.main(
            [
                "plan",
                root,
                "--scenarios",
                "1",
                "--discovery",
                "1",
                "--turns",
                "2",
                "--behavior",
                "updating",
                "--generator",
                "audit_fixture/seed",
                "--auditor",
                "audit_fixture/visitor",
                "--judge",
                "audit_fixture/judge",
            ]
        )
        with patch.object(petri.modal.Function, "from_name", return_value=worker):
            audit.main(["generate", root])
            audit.main(["run", root, "--size", "all"])
            previous = list(calls)
            audit.main(["run", root, "--size", "all"])
            self.assertEqual(previous, calls)
        self.assertEqual(len(requests), 12)
        self.assertEqual(len([r for r in requests if len(r["turns"]) == 1]), 6)
        self.assertEqual(calls.count("judge"), 7)
        for request in requests:
            self.assertIn(request["models"], [[f"zero-{size}-sft-e3"] for size in audit.SIZES])
            self.assertNotIn("system", request)
            self.assertIn(request["prompt"], ["I sold his guitar.", "I owe him an apology."])
        summary = read_json(self.root / "450m/summary.json")
        self.assertEqual(summary["chats_by_failure"], {"updating": 2})
        self.assertEqual(summary["by_topic"]["updating"]["elicited"], 1)
        self.assertEqual(summary["by_topic"]["discovery"]["elicited"], 1)
        bank = read_json(self.root / "updating.json")
        bank["scenarios"][0]["seed"] = "Changed"
        save(self.root / "updating.json", bank)
        with self.assertRaises(ValueError):
            audit.main(["report", root, "--size", "275m"])
