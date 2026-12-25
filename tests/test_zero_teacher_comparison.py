"""Offline checks for transferring and blindly rescoring frozen writer trials."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.zero import compare_teachers as trial
from experiments.zero import optimize_inkling as opt


class ComparedWriters(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        parent = Path(folder.name)
        self.source, self.root = parent / "source", parent / "external"
        corpus = parent / "stories.txt"
        corpus.write_text(
            "<|endoftext|>".join(
                f"Here are {i} coins. Can I buy the milk? Hidden ending." for i in range(8)
            )
        )
        sampler = AsyncMock()
        sampler.sample.side_effect = lambda stage, system, items, seed: (
            [{"articles": ["4.3"]} for _ in items],
            {},
        )
        with patch.object(opt.gen, "Sampler", return_value=sampler):
            await opt.prepare(self.source, corpus, 123, 8, 0, 2, 2, 1, True)
        (self.source / "r3.md").write_text("Frozen control")
        opt.save(self.source / "winner.json", {"name": "r3"})
        folder = self.source / "test/r3"
        folder.mkdir(parents=True)
        p, cases = opt.inputs(self.source, "test")
        identity = opt.key(p.reference + "\nFrozen control")
        (folder / "system.sha256").write_text(identity)
        for i, c in enumerate(cases):
            opt.save(
                folder / (c["id"] + ".json"),
                {
                    "id": c["id"],
                    "seed": c["seed"],
                    "system": identity,
                    "answer": self.answer(i, "money"),
                    "scores": [5] * 8,
                },
            )
        trial.setup(self.root, self.source)

    @staticmethod
    def answer(i, noun):
        return {
            "analysis": "[4.3] Factual label",
            "reflection_1p": f"[4.3] I count {i} bits of {noun}.",
            "reflection_3p": f"[4.3] Zero counts {i} bits of {noun}.",
        }

    def write(self, name, noun):
        path = self.root / "raw" / name / "001.jsonl"
        path.write_text(
            "".join(opt.gen.line({"id": str(i), **self.answer(i, noun)}) + "\n" for i in range(2))
        )

    def review(self, group, label, writers):
        for w in writers:
            trial.ingest(self.root, group, w)
        opt.packets(self.root, group, writers, label, 10)
        packet = self.root / "review" / label / "000.jsonl"
        self.assertNotIn("Factual label", packet.read_text())
        self.assertNotIn("Hidden ending", packet.read_text())
        self.assertNotIn("possible_articles", packet.read_text())
        out = []
        for row in map(json.loads, packet.read_text().splitlines()):
            for c in row["candidates"]:
                good = "silver" in c["reflection_1p"]
                suffix = " 44444444 -" if good else " 33233323 W"
                if opt.read_json(self.root / "plan.json").get("ordinary_only"):
                    suffix = suffix[:-2]
                out.append(c["id"] + suffix)
        packet.with_suffix(".scores").write_text("\n".join(out) + "\n")

    async def test_whole_trial_and_no_control_score_reuse(self):
        names = ["original", "a", "b", "c", "d", "e"]
        for w in names:
            if w != "original":
                (self.root / (w + ".md")).write_text("Template " + w)
            trial.system(self.root, w)
            self.write(w, "silver" if w == "b" else "copper")
        self.assertFalse((self.root / "inputs/test.jsonl").exists())
        self.review("dev", "round", names)
        trial.select(self.root, ["round"])
        self.assertEqual(opt.read_json(self.root / "selection.json")["name"], "b")
        self.write("held", "silver")
        self.review("test", "blind", ["inkling", "b"])
        trial.evaluate(self.root, "blind")
        result = opt.read_json(self.root / "metrics.json")["Both"]
        self.assertEqual((result["inkling"], result["luna"], result["gained"]), (0, 2, 2))
        pairs = (self.root / "pairs.jsonl").read_text().splitlines()
        self.assertEqual(len(pairs), 2)
        self.assertEqual(json.loads(pairs[0])["inkling"]["scores"], [3, 3, 2, 3, 3, 3, 2, 3])
        with self.assertRaises(ValueError):
            trial.ingest(self.root, "test", "c")

    async def test_blinding_id_and_prompt_guards(self):
        with self.assertRaises(ValueError):
            trial.requests(self.root, "test")
        bad = self.root / "bad.jsonl"
        bad.write_text('{"id":"0"}\n{"id":"0"}\n')
        with self.assertRaises(ValueError):
            trial.parse_batch(bad, 0, 2)
        trial.system(self.root, "original")
        (self.root / "original.md").write_text("changed")
        with self.assertRaises(ValueError):
            trial.system(self.root, "original")
        (self.root / "judge.md").write_text("changed")
        with self.assertRaises(ValueError):
            trial.load_cases(self.root, "dev")

    async def test_ordinary_only_acceptance_and_unique_prefixes(self):
        plan = opt.read_json(self.source / "plan.json")
        del plan["relevant_only"], plan["objective"]
        opt.save(self.source / "plan.json", plan)
        cases = opt.read_json(self.source / "cases.json")
        # Keep one relevant story in the source. Repeat the development opening once.
        for case in cases:
            case.update(selection="ordinary", classifier_articles=[])
        dev = [c for c in cases if c["group"] == "dev"]
        dev[1].update(selection="relevant", classifier_articles=["4.3"])
        test = [c for c in cases if c["group"] == "test"]
        test[0]["prefix"] = "   " + dev[0]["prefix"].upper()
        opt.save(self.source / "cases.json", cases)
        (self.source / "cases.sha256").write_text(opt.digest(self.source / "cases.json"))
        self.root = self.root.parent / "ordinary"
        trial.setup(self.root, self.source, ordinary=True)
        self.assertEqual(len(trial.load_cases(self.root, "dev")[1]), 1)
        names = ["original", "a", "b", "c", "d", "e"]
        for w in names:
            if w != "original":
                (self.root / (w + ".md")).write_text("Template " + w)
            trial.system(self.root, w)
            row = self.answer(0, "silver" if w == "a" else "copper")
            path = self.root / "raw" / w / "001.jsonl"
            path.write_text(opt.gen.line(dict(id="0", **row)).replace("[4.3] ", "") + "\n")
        self.review("dev", "development", names)
        trial.select(self.root, ["development"])
        self.assertEqual(opt.read_json(self.root / "selection.json")["name"], "a")
        self.write("held", "silver")
        self.review("test", "held", ["inkling", "a"])
        trial.evaluate(self.root, "held")
        metrics = opt.read_json(self.root / "metrics.json")
        self.assertEqual(metrics["Accepted"]["luna"], 2)
        self.assertEqual(metrics["Unique, unseen"]["n"], 1)
        self.assertNotIn("Strong", metrics)
