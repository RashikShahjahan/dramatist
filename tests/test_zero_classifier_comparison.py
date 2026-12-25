"""Offline checks on stratified classification and reference voting."""

import tempfile
import unittest
from pathlib import Path

from experiments.zero import compare_classifiers as trial


class ClassifierComparison(unittest.TestCase):
    def test_stratified_disjoint_draw_and_weights(self):
        source = [{"source_id": i, "inkling": ["2.4"] if i < 5 else []} for i in range(20)]
        pop, draws = trial.sample(source, {"dev": (3, 2), "test": (6, 2)})
        self.assertEqual(pop, [15, 5])
        self.assertEqual(len({r["source_id"] for rs in draws.values() for r in rs}), 13)
        self.assertEqual(draws, trial.sample(source, {"dev": (3, 2), "test": (6, 2)})[1])
        for split in draws.values():
            weights = trial.weights(split, pop)
            self.assertAlmostEqual(sum(weights), 20)
            self.assertAlmostEqual(
                sum(w for r, w in zip(split, weights, strict=True) if r["inkling"]), 5
            )

    def test_relevance_can_have_no_agreed_article(self):
        r = trial.consensus([["2.3"], ["5.4"], []])
        self.assertTrue(r["relevant"])
        self.assertFalse(r["agreed"])
        self.assertEqual(r["articles"], [])
        agreed = trial.consensus([["2.3"], ["2.3", "2.4"], ["2.4"]])
        self.assertEqual(agreed["articles"], ["2.3", "2.4"])
        self.assertTrue(agreed["agreed"])
        scores = trial.metrics([r, agreed], [[], ["2.3", "2.4"]], [3, 1])
        self.assertEqual(scores["recall"], 0.25)
        self.assertEqual(scores["article_f1"], 1)
        self.assertEqual(scores["coverage"], 0.25)

    def test_wrong_article_and_weighted_false_positives(self):
        rows = [{"relevant": True, "articles": ["2.3"]}, {"relevant": False, "articles": []}]
        m = trial.metrics(rows, [["4.1"], ["2.3"]], [2, 3])
        self.assertEqual(m["precision"], 0.4)
        self.assertEqual(m["recall"], 1)
        self.assertEqual(m["article_f1"], 0)
        self.assertEqual(m["objective"], 0)
        self.assertEqual(trial.metrics(rows, [[], []], [2, 3])["objective"], 0)

    def test_serialization_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = [{"id": "001"}]
            path = root / "labels/dev/a/000.txt"
            trial.freeze(path, "001 3.2,2.4\n")
            self.assertEqual(trial.read_labels(root, "dev", "a", case), [["2.4", "3.2"]])
            for value in ("000 -", "001 0.0", "001 2.4,2.4", "001 -\n001 -", ""):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    trial.read_labels(root, "dev", "a", case)

    def test_bootstrap_is_paired_and_stratified(self):
        rows = [
            {"inkling": ["2.4"], "v1": ["2.4"], "articles": ["2.4"], "relevant": True},
            {"inkling": [], "v1": [], "articles": ["2.3"], "relevant": True},
            {"inkling": [], "v1": [], "articles": [], "relevant": False},
        ]
        ci = trial.intervals(rows, ["inkling", "v1"], [90, 10], draws=50)
        self.assertEqual(ci["delta_inkling"]["recall"], [0, 0])
        self.assertEqual(ci["inkling"]["positive"], [0.1, 0.1])

    def test_blind_packets_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial.freeze(root / "judge.md", "Rubric")
            samples = [
                {"id": "000", "prefix": "Visible", "inkling": ["4.2"]},
                {"id": "001", "prefix": "Second", "inkling": []},
            ]
            for split in ("dev", "test"):
                trial.save(root / f"{split}.json", samples)
            trial.freeze(root / "original.md", trial.data.CLASSIFY)
            original = trial.system(root, "original")
            trial.save(
                root / "plan.json",
                {
                    "hashes": {s: trial.opt.digest(root / f"{s}.json") for s in ("dev", "test")},
                    "population": [90, 10],
                    "judge": trial.opt.digest(root / "judge.md"),
                    "baseline": original,
                },
            )
            with self.assertRaises(ValueError):
                trial.reference(root, "test")
            self.assertFalse((root / "inputs/test").exists())
            names = ["original", "v1", "v2", "v3", "v4", "v5"]
            for name in names[1:]:
                trial.freeze(root / f"{name}.md", name)
                trial.system(root, name)
            for name in [*names, *trial.JUDGES]:
                answer = "000 2.3\n001 -\n" if name in (*trial.JUDGES, "v3") else "000 -\n001 -\n"
                trial.freeze(root / f"labels/dev/{name}/000.txt", answer)
            trial.select(root, names)
            self.assertEqual(trial.opt.read_json(root / "winner.json")["name"], "v3")
            packet = root / "inputs/test/000.jsonl"
            self.assertNotIn("inkling", packet.read_text())
            self.assertNotIn("4.2", packet.read_text())
            packet.write_text("changed")
            with self.assertRaises(ValueError):
                trial.packets(root, "test")
