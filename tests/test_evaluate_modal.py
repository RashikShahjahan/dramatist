"""Offline checks for comparing a full checkpoint sweep against its own SFT."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.modal.evaluate import (
    EXPANDED_STEPS,
    STEPS,
    benchmark_files,
    breakdown,
    compare,
    launch_receipt,
    report,
    verify_epoch,
)


def summary(broken, fidelity):
    row = {
        "conversations": 200,
        "turns": 200,
        "broken": broken,
        "hard_break_rate": broken / 200,
        "character_fidelity": fidelity,
        "factual_consistency": None,
        "factual_claim_turns": 0,
        "distinct_2": 0.5,
        "mean_reply_characters": 81.0,
    }
    return {"overall": row, "scenario": {"identity": row.copy()}}


class TestModalComparison(unittest.TestCase):
    def test_separate_275m_archive_and_nonoverlapping_receipt(self):
        self.assertEqual(
            benchmark_files("275m")[0],
            Path("runs/zero-275m-repaired-inkling/lora3/benchmark.json"),
        )
        self.assertEqual(
            benchmark_files("810m")[1],
            Path("runs/zero-three-size-lora/inkling/810m/lora3/chats/plan.json"),
        )
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("scripts.modal.evaluate.ROOT", root))
        original, suffix = launch_receipt(("450m", "810m"))
        self.assertEqual(suffix, "")
        original.write_text(json.dumps({"plans": {"450m": "a", "810m": "b"}}))
        receipt, suffix = launch_receipt(("275m",))
        self.assertEqual(suffix, "-275m")
        self.assertNotEqual(receipt, original)
        receipt.write_text(json.dumps({"plans": {"275m": "c"}}))
        for size in ("275m", "450m", "810m"):
            with self.assertRaisesRegex(RuntimeError, "existing Modal evaluation"):
                launch_receipt((size,))

    def test_full_epoch_excludes_early_snapshots(self):
        self.assertEqual(STEPS, (0, 100))
        histories = [{"case": k + 10} for k in range(200)]
        settings = {"steps": 100, "batch_size": 8, "rollouts": 4}
        groups = [{"index": i, "prompt": h, "replies": [{}] * 4} for i, h in enumerate(histories)]
        batches = [{"step": i + 1, "groups": groups[2 * i : 2 * i + 2]} for i in range(100)]
        self.assertEqual(verify_epoch(batches, histories, settings), 200)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_epoch(batches[:75], histories, settings)
        batches[-1]["groups"][0] = groups[0]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            verify_epoch(batches, histories, settings)

    def test_expanded_uses_two_distinct_baselines(self):
        data = {0: summary(10, 2.75), 100: summary(4, 2.90), 190: summary(5, 2.95)}
        self.assertEqual(tuple(data), EXPANDED_STEPS)
        results = compare(data)
        self.assertEqual(results[190]["delta_vs_sft"]["broken"], -5)
        self.assertEqual(results[190]["delta_vs_previous_rl"]["broken"], 1)
        self.assertAlmostEqual(results[190]["delta_vs_previous_rl"]["character_fidelity"], 0.05)
        self.assertIn("RL 190 versus RL 100", report("810m", "matched", results))

    def test_relative_to_control(self):
        data = {
            0: summary(3, 2.9),
            25: summary(6, 2.9),
            50: summary(4, 2.7),
            75: summary(4, 2.8),
            100: summary(4, 2.8),
        }
        results = compare(data)
        self.assertEqual(results[75]["scenario_changes"]["identity"]["broken"], 1)
        self.assertAlmostEqual(results[100]["delta_vs_sft"]["character_fidelity"], -0.1)
        self.assertNotIn("factual_consistency", results[25]["delta_vs_sft"])
        table = report("450m", "development", json.loads(json.dumps(results)))
        self.assertIn("SFT epoch 3", table)
        self.assertIn("RL 100", table)
        self.assertIn("+0.5", table)
        self.assertIn("| Identity | +0.000 | -0.200 | -0.100 | -0.100 |", breakdown(results))

    def test_reject_mixed_suites_or_changed_case_counts(self):
        for section in ("overall", "scenario"):
            rl = summary(2, 2.8)
            row = rl["overall"] if section == "overall" else rl["scenario"]["identity"]
            row["conversations"] = 199
            with self.assertRaises(ValueError):
                compare({0: summary(3, 2.7), 25: rl})
