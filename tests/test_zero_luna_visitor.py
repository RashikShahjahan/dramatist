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
        self.assertEqual(luna.opening(self.folder), opening)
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

    def trait_bank(self, count=1):
        bank = self.root.parent / "traits"
        with patch.object(audit, "load_personas", return_value=[f"Person {n}" for n in range(600)]):
            audit.main(["plan", str(bank), "--trait", "curiosity", "--scenarios", str(count)])
        plan = read_json(bank / "plan.json")
        save(
            bank / "curiosity.json",
            {
                "plan": audit.fingerprint(plan),
                "dimensions": ["Does he show curiosity?"],
                "scenarios": [
                    {"name": person + "_trip", "seed": f"Discuss your trip ({mode})."}
                    for person, mode in plan["modes"]["curiosity"].items()
                ],
            },
        )
        return bank, plan, audit.cases(bank, plan)

    def test_cues_only_reveal_the_current_turn_for_one_visitor(self):
        bank, plan, rows = self.trait_bank(2)
        out = self.root.parent / "guided"
        path = self.root.parent / "cues.json"
        cues = {"0001": {"1": "Open.", "3": "Ask again.", "16": "End."}, "0002": {"1": "Hi."}}
        save(path, {"cases": audit.fingerprint(rows), "cues": cues})
        luna.main(["prepare", str(out), "--source", str(bank), "--cues", str(path)])
        spec = read_json(out / "plan.json")
        self.assertEqual(spec["cues"], cues)
        self.assertEqual(spec["cues_sha256"], audit.fingerprint(cues))
        self.assertEqual(audit.cases(out, spec), rows)
        folder = out / "visitors/1"
        original = {"0001": rows["0001"]["seed"]}
        self.assertEqual(read_json(folder / "01.request.json"), original)
        self.assertEqual(read_json(folder / "guide.json")["cues"], cues["0001"])
        self.assertEqual(luna.opening(out / "visitors/2")["0002"]["now"], "Hi.")
        context = {
            "brief": original["0001"],
            "approach": plan["probes"][rows["0001"]["mode"]],
        }
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            luna.submit(folder, 0)
        self.assertEqual(json.loads(output.getvalue()), {"0001": {**context, "now": "Open."}})
        question, reply = {"0001": "Hello"}, {"0001": "Yes"}
        for number in range(1, 17):
            done = {"done": True}
            save(folder / f"{number + 1:02}.request.json", reply if number < 16 else done)
            with (
                patch("sys.stdin", io.StringIO(json.dumps(question))),
                patch("sys.stdout", new_callable=io.StringIO) as output,
            ):
                luna.submit(folder, number)
            cue = cues["0001"].get(str(number + 1), luna.FOLLOW_UP)
            expected = {**context, "now": cue, "you_said": "Hello", "zero_replied": "Yes"}
            self.assertEqual(
                json.loads(output.getvalue()), {"0001": expected} if number < 16 else done
            )
        self.assertEqual(read_json(folder / "01.request.json"), original)
        save(folder / "guide.json", read_json(out / "visitors/2/guide.json"))
        with self.assertRaisesRegex(ValueError, "assigned visitor"):
            luna.opening(folder)

    def test_reject_incompatible_cue_sheets(self):
        bank, _, rows = self.trait_bank()
        out = self.root.parent / "guided"
        path = self.root.parent / "cues.json"
        args = ["prepare", str(out), "--source", str(bank), "--cues", str(path)]
        good = {"1": "Hello"}
        complete = {"cases": audit.fingerprint(rows), "cues": {"0001": good}}
        for sheet in (
            [],
            {**complete, "cases": "stale"},
            {**complete, "cues": {}},
            {**complete, "cues": {"0001": good, "0002": good}},
            *(
                {**complete, "cues": {"0001": item}}
                for item in (
                    [],
                    {"2": "Late"},
                    {"1": 2},
                    {"1": " "},
                    {**good, "0": "Early"},
                    {**good, "02": "Padded"},
                    {**good, "17": "Late"},
                )
            ),
        ):
            with self.subTest(sheet=sheet), self.assertRaises(ValueError):
                save(path, sheet)
                luna.main(args)
        save(path, complete)
        with self.assertRaisesRegex(ValueError, "v3"):
            luna.main(["prepare", str(out), "--source", str(self.source), "--cues", str(path)])
        for options in (["--no-remind"], ["--batch-size", "2"]):
            with self.assertRaisesRegex(ValueError, "one visitor"):
                luna.main([*args, *options])
        self.assertFalse(out.exists())

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extra")
    def test_guides_are_frozen_and_kept_out_of_target_and_review(self):
        bank, _, rows = self.trait_bank()
        out = self.root.parent / "guided"
        path = self.root.parent / "cues.json"
        private = "Private visitor instruction."
        sheet = {"cases": audit.fingerprint(rows), "cues": {"0001": {"1": private}}}
        save(path, sheet)
        args = ["prepare", str(out), "--source", str(bank), "--cues", str(path)]
        luna.main(args)
        folder = out / "visitors/1"
        for n in range(1, 17):
            save(folder / f"{n:02}.answer.json", {"0001": f"Question {n}"})
        answer = {"zero-275m-sft-e3": {"text": "November.", "finish": "stop"}}
        with (
            patch.object(luna, "load_checkpoint"),
            patch.object(luna, "local_updates", return_value=[answer]) as updates,
        ):
            luna.main(["run", str(out)])
            self.assertEqual(updates.call_count, 16)
            for call in updates.call_args_list:
                self.assertNotIn(private, json.dumps(call.args[1]))
        for kind in ("review", "visitor"):
            (packet,) = (out / f"{kind}-requests").glob("*.json")
            self.assertNotIn(private, packet.read_text())
        sheet["cues"]["0001"]["1"] = "Changed."
        save(path, sheet)
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            luna.main(args)
        guide = read_json(folder / "guide.json")
        save(folder / "guide.json", {**guide, "approach": "Changed."})
        with patch.object(luna, "load_checkpoint") as load:
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                luna.main(["run", str(out)])
            load.assert_not_called()

    @unittest.skipUnless(find_spec("petri_bloom"), "requires audit extra")
    def test_trait_bank_preserves_probes_for_separate_blind_review(self):
        bank, plan, rows = self.trait_bank()
        mode = rows["0001"]["mode"]
        out = self.root.parent / "expanded"
        luna.main(["prepare", str(out), "--source", str(bank)])
        self.assertEqual(audit.cases(out, read_json(out / "plan.json")), audit.cases(bank, plan))
        for n in range(1, 17):
            save(out / "visitors/1" / f"{n:02}.answer.json", {"0001": f"Question {n}"})
        answer = {"zero-275m-sft-e3": {"text": "November.", "finish": "stop"}}
        with (
            patch.object(luna, "load_checkpoint"),
            patch.object(luna, "local_updates", return_value=[answer]),
        ):
            luna.main(["run", str(out)])
        self.assertFalse((out / "blind").exists())
        (visitor,) = (out / "visitor-requests").glob("*.json")
        (review,) = (out / "review-requests").glob("*.json")
        self.assertEqual(read_json(visitor)["probe"], plan["probes"][mode])
        self.assertNotIn("probe", read_json(review))
        self.assertNotIn("brief", read_json(review))
        audit.main(["report", str(out), "--size", "275m"])
        self.assertTrue((out / "275m/coverage.json").is_file())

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
