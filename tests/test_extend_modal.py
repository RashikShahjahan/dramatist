"""Validate the 190 to 300 continuation without opening a GPU or a judge connection."""

import unittest

from scripts.modal.evaluate import compare, report
from scripts.modal.extend import SNAPSHOTS, branch_plan, verify_tail
from scripts.modal.reinforce import fingerprint


class TestContinuation(unittest.TestCase):
    def test_new_plan_preserves_parent(self):
        original = {
            "settings": {"steps": 190, "seed": 42},
            "reward": {"snapshots": [0, 50, 100, 150, 190], "version": "zero-e3-b"},
        }
        before = fingerprint(original)
        new = branch_plan(original)
        self.assertEqual(new["settings"], {"steps": 300, "seed": 42})
        self.assertEqual(new["reward"]["snapshots"], SNAPSHOTS)
        self.assertEqual(new["reward"]["version"], original["reward"]["version"])
        self.assertEqual(new["continuation"]["parent"], before)
        self.assertEqual(fingerprint(original), before)
        with self.assertRaises(ValueError):
            branch_plan(new)

    def test_only_second_pass_after_step_190(self):
        prompts = [{"case": i} for i in range(380)]
        schedule = [(191 + i, [2 * i, 2 * i + 1]) for i in range(110)]
        batches = [
            {
                "step": step,
                "groups": [{"index": i, "prompt": prompts[i], "replies": [{}] * 4} for i in ids],
            }
            for step, ids in schedule
        ]
        self.assertEqual(verify_tail(batches, prompts, schedule), 220)
        with self.assertRaises(ValueError):
            verify_tail(batches[1:], prompts, schedule)
        batches[0]["groups"][0]["replies"].pop()
        with self.assertRaises(ValueError):
            verify_tail(batches, prompts, schedule)

    def test_all_comparisons(self):
        def summary(n):
            overall = {
                "conversations": 250,
                "turns": 4000,
                "broken": n,
                "hard_break_rate": n / 250,
                "character_fidelity": 2.9,
                "mean_reply_characters": 80,
                "distinct_2": 0.2,
                "factual_consistency": 2.9,
                "factual_claim_turns": 1500,
            }
            return {"overall": overall, "scenario": {"casual": overall}}

        rows = compare({0: summary(20), 100: summary(10), 190: summary(8), 300: summary(7)})
        self.assertEqual(rows[300]["delta_vs_sft"]["broken"], -13)
        self.assertEqual(rows[300]["delta_vs_rl_100"]["broken"], -3)
        self.assertEqual(rows[300]["delta_vs_rl_190"]["broken"], -1)
        self.assertIn("RL 300 versus RL 190", report("275m", "matched", rows))
