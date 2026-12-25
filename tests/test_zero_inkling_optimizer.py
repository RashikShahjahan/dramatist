"""Offline regression checks for masked first-draft evaluations."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from experiments.zero import optimize_inkling as opt


class Trials(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = self.root / "stories.txt"
        source.write_text(
            "<|endoftext|>".join(
                f"The park had {i} toys. The girl stopped. Hidden ending {i}." for i in range(9)
            )
        )
        sampler = AsyncMock()
        sampler.sample.side_effect = lambda stage, system, items, seed: (
            [{"articles": []} for _ in items],
            {},
        )
        with patch.object(opt.gen, "Sampler", return_value=sampler):
            await opt.prepare(self.root, source, 3, 8, 1, 4, 4, 1)
        (self.root / "edit.md").write_text("PRIVATE_VARIANT")
        self.calls = []

        async def sample(stage, system, items, seed):
            self.calls.append((items, seed))
            if "PRIVATE_VARIANT" in system:
                return [
                    {
                        "analysis": "FACTUAL_NOTE",
                        "reflection_1p": f"I like toy {seed}.",
                        "reflection_3p": f"Zero likes toy {seed}.",
                    }
                ], {}
            return [{}], {}

        self.sampler = AsyncMock()
        self.sampler.sample.side_effect = sample
        self.names = ["baseline", "edit"]

    async def test_pairs_resume_and_isolation(self):
        await opt.trial(self.root, "dev", self.names, 2, self.sampler)
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(len(set(map(str, self.calls))), 4)
        self.assertNotIn("Hidden ending", str(self.calls))
        await opt.trial(self.root, "dev", self.names, 2, self.sampler)
        self.assertEqual(len(self.calls), 8)
        opt.packets(self.root, "dev", self.names, "blind", 4)
        path = self.root / "review/blind/000.jsonl"
        for hidden in ["PRIVATE_VARIANT", "FACTUAL_NOTE", "classifier_articles", "seed", "edit"]:
            self.assertNotIn(hidden, path.read_text())
        (self.root / "edit.md").write_text("changed")
        with self.assertRaises(ValueError):
            await opt.trial(self.root, "dev", self.names, 1, self.sampler)

    async def test_lock_counts_failures_and_checks_score_ids(self):
        await opt.trial(self.root, "dev", self.names, 1, self.sampler)
        opt.packets(self.root, "dev", self.names, "blind", 4)
        scores = self.root / "review/blind/000.scores"
        for text in ["0000 44444444\n", "0000 44215444\n0000 54444444\n", "0000 66666666\n"]:
            scores.write_text(text)
            with self.assertRaises(ValueError):
                opt.read_scores(self.root, "blind")
        scores.write_text("0000 44444444\n0001 55555552\n0002 33333333\n0003 33335555\n")
        opt.lock(self.root, ["blind"])
        report = json.loads((self.root / "winner.json").read_text())
        self.assertEqual(report["results"]["edit"]["accepted"], 2)
        self.assertEqual(report["results"]["baseline"]["valid"], 0)
        self.assertEqual(report["results"]["baseline"]["total"], 4)
        with self.assertRaises(ValueError):
            await opt.trial(self.root, "test", ["baseline", "different"], 1, self.sampler)
        await opt.trial(self.root, "test", self.names, 1, self.sampler)
        self.assertFalse(set(map(str, self.calls[:8])) & set(map(str, self.calls[8:])))

        opt.packets(self.root, "test", self.names, "held", 4)
        held = self.root / "review/held/000.scores"
        held.write_text(scores.read_text())
        opt.report(self.root, "held")
        stats = opt.read_json(self.root / "paired.json")["All"]
        self.assertEqual((stats["n"], stats["gained"], stats["lost"]), (4, 2, 0))
        pairs = (self.root / "paired.jsonl").read_text().splitlines()
        self.assertEqual(len(pairs), 4)
        self.assertEqual(sum(json.loads(row)["edit"]["verdict"] == "Pass" for row in pairs), 2)

    async def test_tampering_and_name_validation(self):
        for name in ["../bad", ".", "x/y", ""]:
            with self.assertRaises(ValueError):
                opt.validate_name(name)
        (self.root / "judge.md").write_text("different")
        with self.assertRaises(ValueError):
            opt.inputs(self.root, "dev")

    def test_prefix_exclusion_and_grounding_yield(self):
        rows = [{"text": s, "cut": len(s)} for s in ["An old story", "A   cat", "a CAT", "A dog"]]
        unique = list(opt.unique_prefixes(rows, ["an OLD story"]))
        self.assertEqual(unique, [rows[1], rows[3]])
        drafts = [
            {"case": {"id": i}, "error": None, "answer": {"articles": [] if i == 2 else ["4.3"]}}
            for i in range(4)
        ]
        scores = {("a", i): [4] * 8 for i in range(4)}
        scores["a", 1][6] = 3
        scores["a", 3][0] = 1
        reasons = {("a", i): reason for i, reason in enumerate(["-", "S", "-", "-"])}
        decisions = {0: True, 1: True, 2: True, 3: False}
        m = opt.grounding_metrics(drafts, scores, "a", reasons, decisions)
        self.assertEqual((m["strong"], m["accepted_strong"], m["joint"]), (2, 1, 60))
        self.assertEqual(m["shallow"], 1)

    def test_cue_expansion_is_optional_and_only_sees_suggested_articles(self):
        p = opt.data.Prompts()
        row = {"id": "0", "possible_articles": ["4.3"]}
        self.assertEqual(p.writer_system("standard", [row]), "standard")
        rendered = p.writer_system("focus {{reading_cues}}", [row])
        self.assertEqual(rendered, "focus Item 0 [4.3] " + p.cues["4.3"])

    async def test_relevant_only_requires_enough_cases_and_scored_diagnostics(self):
        folder = self.root / "relevant"
        source = self.root / "stories.txt"
        classifier = AsyncMock()
        classifier.sample.side_effect = lambda stage, system, items, seed: (
            [{"articles": ["4.3"] if i % 2 == 0 else []} for i, _ in enumerate(items)],
            {},
        )
        with patch.object(opt.gen, "Sampler", return_value=classifier):
            with self.assertRaisesRegex(ValueError, "Only 4 relevant"):
                await opt.prepare(self.root / "short", source, 3, 8, 1, 2, 3, 1, True)
            await opt.prepare(folder, source, 3, 8, 1, 2, 2, 1, True)
        cases = opt.read_json(folder / "cases.json")
        self.assertEqual(len(cases), 4)
        self.assertTrue(all(r["selection"] == "relevant" for r in cases))
        (folder / "edit.md").write_text("PRIVATE_VARIANT {{reading_cues}}")
        await opt.trial(folder, "dev", self.names, 1, self.sampler)
        opt.packets(folder, "dev", self.names, "blind", 2)
        scores = folder / "review/blind/000.scores"
        scores.write_text("0000 44444444\n0001 44244424 M\n")
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            opt.read_scores(folder, "blind")
        scores.write_text("0000 44444444 -\n0001 44244424 M\n")
        opt.lock(folder, ["blind"])
        result = opt.read_json(folder / "winner.json")["results"]["edit"]
        self.assertEqual((result["missing"], result["accepted"], result["joint"]), (1, 1, 0))
        await opt.trial(folder, "test", self.names, 1, self.sampler)
        opt.packets(folder, "test", self.names, "held", 2)
        (folder / "review/held/000.scores").write_text(scores.read_text())
        opt.report(folder, "held")
        self.assertIn("| 4.3 | edit | 2 | 2 | 1 |", (folder / "articles.md").read_text())
        self.assertEqual(opt.read_json(folder / "paired.json")["Strong citations"]["selected"], 0)
