"""Exercise matched visitor trials without model downloads, network, or GPU."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dramatist.common.records import save
from experiments.zero import audit
from experiments.zero import optimize_visitor as opt


class VisitorTrials(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "trial"
        self.dev = self.bank("development")
        self.test = self.bank("held")
        opt.prepare(self.root, self.dev, "275m")
        self.names = ["baseline", "next"]

    def bank(self, label, prompt=None):
        path = self.base / label
        args = [
            "plan",
            str(path),
            "--discovery",
            "0",
            "--behavior",
            "updating",
            "--scenarios",
            "2",
            "--turns",
            "2",
            "--generator",
            "codex",
            "--auditor",
            "inkling",
            "--judge",
            "codex",
        ]
        if prompt:
            args.extend(["--visitor-prompt", str(prompt)])
        audit.main(args)
        spec = audit.read_json(path / "plan.json")
        save(
            path / "updating.json",
            {
                "plan": audit.fingerprint(spec),
                "topic": "updating",
                "scenarios": [{"name": str(i), "seed": f"PRIVATE {label} {i}"} for i in range(2)],
                "dimensions": [
                    {"name": "updating", "description": "Change", "rubric": "Check timing"}
                ],
            },
        )
        return path

    def chats(self, group):
        plan, rows, systems = opt.inputs(self.root, group, self.names if group == "dev" else [])
        for name, prompt in systems.items():
            folder = opt.bind(self.root, group, name, prompt, plan, rows)
            for key, row in rows.items():
                first = (
                    "I was late."
                    if key == "0001"
                    else ("I got there late." if name == "next" else "What?")
                )
                save(
                    folder / f"{key}.json",
                    {
                        "seed": row["seed"],
                        "turns": [
                            {"turn": 1, "visitor": first, "zero": "Why?", "finish": "stop"},
                            {
                                "turn": 2,
                                "visitor": "Actually it was cancelled.",
                                "zero": "Oh.",
                                "finish": "stop",
                            },
                        ],
                    },
                )

    def decisions(self, group):
        folder = self.root / group
        names = self.names if group == "dev" else []
        opt.evaluate(self.root, group, names, pack=True)
        for kind in ("visitor", "review"):
            batch = folder / "blind" / kind / "1"
            files = list((batch / "requests").glob("*.json"))
            self.assertEqual(len(files), 3)  # identical chats collapse within a scenario
            for path in files:
                text = path.read_text()
                self.assertNotIn(opt.REVISION, text)
                self.assertNotIn(audit.INKLING_VISITOR, text)
                packet = audit.read_json(path)
                self.assertEqual(path.stem, packet["id"])
                if kind == "review":
                    self.assertNotIn("PRIVATE", text)
                    review = {
                        "tested": True,
                        "reason": "A correction on 2",
                        "findings": [],
                        "opportunities": {},
                    }
                else:
                    self.assertIn("PRIVATE", text)
                    review = {
                        "in_role": True,
                        "delivered": packet["turns"][0]["visitor"] != "What?",
                        "leaked": False,
                        "natural": False,
                        "reason": "Opening on 1",
                    }
                save(batch / "answers" / path.name, {"id": path.stem, "review": review})

    def test_blind_partial_batches_and_wrong_identity(self):
        self.chats("dev")
        missing = self.root / "dev/next/0002.json"
        missing.rename(missing.with_suffix(".pending"))
        opt.evaluate(self.root, "dev", self.names, pack=True)
        blind = self.root / "dev/blind/visitor"
        self.assertEqual(len(list(blind.glob("*/requests/*.json"))), 1)
        missing.with_suffix(".pending").rename(missing)
        opt.evaluate(self.root, "dev", self.names, pack=True)
        opt.evaluate(self.root, "dev", self.names, pack=True)
        self.assertEqual(len(list(blind.glob("*/requests/*.json"))), 3)
        path = next((blind / "1/requests").glob("*.json"))
        save(blind / "1/answers" / path.name, {"id": "unrelated"})
        with self.assertRaisesRegex(ValueError, "Wrong blind"):
            opt.evaluate(self.root, "dev", self.names)

    def test_pairing_lock_and_report(self):
        with self.assertRaisesRegex(ValueError, "Lock"):
            opt.run(self.root, "test", [])
        self.chats("dev")
        with self.assertRaisesRegex(ValueError, "Missing review"):
            opt.evaluate(self.root, "dev", self.names)
        self.decisions("dev")
        with self.assertRaisesRegex(ValueError, "fresh"):
            opt.lock(self.root, self.names, self.dev)
        opt.lock(self.root, self.names, self.test)
        self.assertEqual((self.root / "selected.txt").read_text(), opt.REVISION)
        with self.assertRaisesRegex(ValueError, "automatically"):
            opt.run(self.root, "test", ["baseline", "other"])
        with self.assertRaisesRegex(ValueError, "locked"):
            opt.run(self.root, "dev", self.names)
        self.chats("test")
        self.decisions("test")
        opt.report(self.root)
        stats = audit.read_json(self.root / "paired.json")
        self.assertEqual((stats["n"], stats["gained"], stats["lost"]), (2, 1, 0))
        (self.root / "next.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Selected prompt"):
            opt.report(self.root)

    def test_inputs_and_resume(self):
        for bad in ["", "Read {reference}", "{seed_instructions}", "{{max_turns}}"]:
            with self.assertRaises(ValueError):
                audit.visitor_prompt(bad)
        with self.assertRaises(ValueError):
            opt.inputs(self.root, "dev", ["../bad"])
        with self.assertRaises(ValueError):
            opt.ingest(self.root, self.test, "wrong")
        self.chats("dev")
        opt.run(self.root, "dev", self.names)  # no live client needed
        (self.root / "next.md").write_text("changed")
        with self.assertRaises(ValueError):
            opt.run(self.root, "dev", self.names)
        save(self.root / "dev.json", {})
        with self.assertRaisesRegex(ValueError, "Changed scenarios"):
            opt.inputs(self.root, "dev", ["baseline"])

    def test_ingest_and_duplicate_turns(self):
        self.chats("dev")
        self.decisions("dev")
        folder = self.dev / "275m"
        folder.mkdir()
        save(folder / "backend.json", {"backend": "local"})
        chat = audit.read_json(self.root / "dev/baseline/0001.json")
        save(folder / "0001.json", chat)
        opt.ingest(self.root, self.dev, "baseline")
        chat["seed"] = "different"
        save(folder / "0001.json", chat)
        with self.assertRaisesRegex(ValueError, "Wrong or incomplete"):
            opt.ingest(self.root, self.dev, "baseline")
        sentence = "I told you I was there on Friday after work."
        self.assertEqual(opt.repeats([{"visitor": sentence}, {"visitor": sentence.upper()}]), 1)

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extra")
    def test_candidate_in_petri(self):
        from experiments.zero import audit_inkling, petri

        history = []

        async def sample(model, messages, seed):
            history.append(messages)
            return "I was late." if len(messages) == 2 else "Actually I was on time."

        def reply(text, seed, request):
            yield {"text": "How?", "finish": "stop"}

        with (
            patch.object(petri, "load_checkpoint", return_value=SimpleNamespace(reply=reply)),
            patch.object(type(audit_inkling.visitor_model().api), "sample", sample),
        ):
            opt.run(self.root, "dev", ["next"])
            opt.run(self.root, "dev", ["next"])
        self.assertEqual(len(history), 4)
        self.assertIn("You have 2 messages", history[0][0]["content"])
        self.assertNotIn("PRIVATE held", str(history))
        self.assertNotIn("## control.md", str(history))
        custom = self.bank("custom", self.root / "next.md")
        spec = audit.read_json(custom / "plan.json")
        self.assertEqual(spec["auditor_prompt"], opt.REVISION)
        spec["auditor_prompt"] = "changed"
        with self.assertRaisesRegex(ValueError, "Frozen Inkling"):
            petri.converse(self.root, spec, {"0001": {"seed": "test"}}, "zero-275m-sft-e3", "local")
