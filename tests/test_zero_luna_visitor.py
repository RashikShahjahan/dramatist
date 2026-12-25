import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from dramatist.common.profiles import read_json
from dramatist.common.records import save
from experiments.zero import audit
from experiments.zero import luna_visitor as luna


class LunaVisitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        source = Path(temp.name) / "source"
        self.source = source
        self.root = Path(temp.name) / "trial"
        audit.main(
            [
                "plan",
                str(source),
                "--discovery",
                "2",
                "--scenarios",
                "0",
                "--turns",
                "16",
                "--auditor",
                "inkling",
                "--judge",
                "codex",
                "--generator",
                "codex",
            ]
        )
        luna.main(
            ["prepare", str(self.root), "--source", str(source), "--batch-size", "2", "--no-remind"]
        )
        self.folder = self.root / "visitors/1"
        self.spec = read_json(self.root / "plan.json")
        self.rows = audit.cases(source, read_json(source / "plan.json"))

    def test_cli_isolates_each_visitor_by_default(self):
        root = self.root.parent / "isolated"
        luna.main(["prepare", str(root), "--source", str(self.source)])
        spec = read_json(root / "plan.json")
        self.assertTrue(spec["remind"])
        self.assertEqual(spec["batch_size"], 1)
        for batch, key in enumerate(self.rows, 1):
            folder = root / "visitors" / str(batch)
            self.assertEqual(read_json(folder / "01.request.json"), {key: self.rows[key]["seed"]})

    def test_handoff(self):
        opening = read_json(self.folder / "01.request.json")
        self.assertEqual(opening, {k: row["seed"] for k, row in self.rows.items()})
        self.assertEqual(self.spec["auditor"], "gpt-6-luna")
        with patch("sys.stdin", io.StringIO('{"0001":"Hello"}')), self.assertRaises(ValueError):
            luna.submit(self.folder, 1)
        save(self.folder / "02.request.json", dict.fromkeys(opening, "Hi"))
        for line in ["Hello", "Hello", "Changed"]:
            data = dict.fromkeys(opening, line)
            with patch("sys.stdin", io.StringIO(json.dumps(data))):
                if line == "Changed":
                    with self.assertRaisesRegex(ValueError, "Changed inputs"):
                        luna.submit(self.folder, 1)
                else:
                    luna.submit(self.folder, 1)

    def test_reminders_match_the_private_brief(self):
        root = self.root.parent / "reminders"
        prompt = self.folder / "prompt.md"
        luna.prepare(root, self.source, prompt, remind=True, batch_size=1)
        for batch, (key, row) in enumerate(self.rows.items(), 1):
            folder = root / "visitors" / str(batch)
            lines = {key: f"Question {key}"}
            save(folder / "02.request.json", {key: "Hello"})
            with (
                patch("sys.stdin", io.StringIO(json.dumps(lines))),
                patch("sys.stdout", new_callable=io.StringIO) as output,
            ):
                luna.submit(folder, 1)
            self.assertEqual(
                json.loads(output.getvalue()),
                {key: {"brief": row["seed"], "you_said": lines[key], "zero_replied": "Hello"}},
            )
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            luna.prepare(root, self.source, prompt, remind=False, batch_size=1)
        changed = root / "changed.md"
        changed.write_text("A new prompt")
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            luna.prepare(root, self.source, changed, remind=True, batch_size=1)

    def test_history_is_grouped_by_id(self):
        root = self.root.parent / "history"
        luna.prepare(root, self.source, self.folder / "prompt.md", history=True)
        folder = root / "visitors/1"
        for n in (1, 2):
            lines = {k: f"{k} says {n}" for k in self.rows}
            save(folder / f"{n:02}.answer.json", lines)
        replies = {k: f"Hello {k}" for k in reversed(self.rows)}
        result = luna.reminders(folder, 2, lines, replies)
        for key in self.rows:
            self.assertEqual(result[key]["you_said"], [f"{key} says 1", f"{key} says 2"])
            self.assertEqual(result[key]["zero_replied"], replies[key])
        with self.assertRaisesRegex(ValueError, "Reply IDs"):
            luna.reminders(folder, 2, lines, {"other": "wrong"})

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extra")
    def test_resumed_transcripts_and_blind_packets(self):
        for n in range(1, 17):
            save(self.folder / f"{n:02}.answer.json", {k: f"{k} says {n}" for k in self.rows})

        def answer(models, request, names):
            n = len(request["turns"]) + 1
            self.assertEqual(set(request), {"prompt", "turns", "models", "seed", *audit.DECODE})
            self.assertTrue(request["prompt"].endswith(f"says {n}"))
            yield {names[0]: {"text": f"Reply {n}", "finish": "stop"}}

        with (
            patch.object(luna, "load_checkpoint"),
            patch.object(luna, "local_updates", side_effect=answer) as reply,
        ):
            luna.run(self.root, self.spec, self.rows)
            luna.run(self.root, self.spec, self.rows)
            self.assertEqual(reply.call_count, 32)
            self.assertEqual(read_json(self.folder / "17.request.json"), {"done": True})
            for kind in ("visitor", "review"):
                requests = list((self.root / "blind" / kind).glob("*/requests/*.json"))
                self.assertEqual(len(requests), 2)
                for path in requests:
                    packet = read_json(path)
                    self.assertEqual("brief" in packet, kind == "visitor")
                    self.assertNotIn("gpt-6-luna", path.read_text())
                    self.assertEqual(len(packet["turns"]), 16)
            save(self.folder / "04.answer.json", dict.fromkeys(self.rows, "Edited"))
            with self.assertRaisesRegex(ValueError, "Changed input"):
                luna.run(self.root, self.spec, self.rows)
