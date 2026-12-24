"""Regression checks for the versioned training data."""

import unittest
from collections import Counter

from dramatist.rl import zero_group, zero_repeat
from experiments.zero.expand_zero_e3 import DEST, OUTPUT, scale


class ExpandedZeroTests(unittest.TestCase):
    def test_one_epoch_with_same_reward(self):
        original = zero_group.study()
        expanded = zero_group.study(zero_group.EXPANDED)
        for study, count in [(original, 200), (expanded, 380)]:
            settings = study["settings"]
            self.assertEqual(
                settings["steps"] * settings["batch_size"], count * settings["rollouts"]
            )
            self.assertEqual(study["snapshots"][-1], settings["steps"])
        for size, spec in original["models"].items():
            self.assertEqual(scale(spec["per_split"], 380), expanded["models"][size]["per_split"])
            plans = [zero_repeat.make_plan(s, size) for s in (original, expanded)]
            for plan in plans:
                del plan["reward"]["snapshots"]
            self.assertEqual(*plans)

    @unittest.skipUnless((DEST / "275m/train.json").exists(), "local Zero splits required")
    def test_frozen_superset(self):
        for size in zero_group.study()["models"]:
            train = DEST / size / "train.json"
            original = zero_repeat.check_e3_split(size, "train", OUTPUT / size / "train.json")
            expanded = zero_repeat.check_e3_split(size, "train", train, zero_group.EXPANDED)
            self.assertEqual(original["prompts"], expanded["prompts"][:200])
            self.assertEqual(len({p["case"] for p in expanded["prompts"]}), 380)
            self.assertEqual(
                Counter(p["kind"] for p in expanded["prompts"]), scale(original["counts"], 380)
            )
            zero_repeat.check_e3_split(size, "development", DEST / size / "development.json")
            with self.assertRaises(ValueError):
                zero_repeat.check_e3_split(size, "train", train)
            with self.assertRaises(ValueError):
                zero_repeat.check_e3_split(
                    size, "train", OUTPUT / size / "train.json", zero_group.EXPANDED
                )
