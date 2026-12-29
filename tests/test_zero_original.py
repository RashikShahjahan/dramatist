"""Offline invariants for the matched original Zero comparison."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dramatist.common.records import save
from experiments.zero import audit, audit_radar, visitor_v3
from experiments.zero import original_zero as zero
from experiments.zero import original_zero_results as results


class OriginalZeroTests(unittest.TestCase):
    def test_backend_requires_original_checkpoint_and_native_position_setting(self):
        weights = {"shard": "example"}
        signature = audit.fingerprint(weights)
        spec = {
            "target_model": zero.MODEL,
            "revision": zero.REVISION,
            "targets": {"8b": signature},
            "weight_files": weights,
            "stop_token_ids": [151645, 151643],
            "rope_theta": 1000000,
            "review_size": "8b",
        }
        with (
            patch.object(audit, "ORIGINAL_WEIGHTS", signature),
            tempfile.TemporaryDirectory() as tmp,
        ):
            folder = Path(tmp) / "8b"
            folder.mkdir()
            save(folder / "backend.json", audit.ORIGINAL)
            visitor_v3.audit_journals(folder, spec, {})
            for change in (
                {"revision": "other"},
                {"rope_theta": 10000},
                {"stop_token_ids": [151645]},
                {"weight_files": {}},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    visitor_v3.audit_journals(folder, {**spec, **change}, {})
            save(folder / "backend.json", dict(audit.ORIGINAL, dtype="float16"))
            with self.assertRaises(ValueError):
                visitor_v3.audit_journals(folder, spec, {})

    def test_only_dialogue_and_seed_reach_zero(self):
        turns = [{"visitor": "Hi", "zero": "Hello", "seed": 5, "topic": "hidden"}]
        lines = ["Hi", "Hello", "Who are you?"]
        self.assertEqual(
            zero.request(zero.MODEL, turns, lines[-1]),
            {"lines": lines, "seed": int(audit.fingerprint(lines)[:8], 16)},
        )

    def test_original_label_and_factual_flags(self):
        traits = {"voice": {"family": "expressive"}}
        stats = {"reviewed": 3, "valid": 2, "valid_elicited": 1, "flagged": 2, "claims": 3}
        summary = {"by_topic": {"voice": stats}, "fact_checks": {}, "cases": {"secret": "hidden"}}
        chart = audit_radar.render(
            traits, {s: summary for s in (*audit.SIZES, "8b")}, followup=True
        )
        self.assertIn("Original Zero · 8B BF16", chart)
        self.assertNotIn("secret", chart)
        data = json.loads(chart.split("hasFlags} = ")[1].split(";\n")[0])
        self.assertEqual(list(data["results"]), ["275M", "450M", "810M", "8B"])
        self.assertEqual(
            data["results"]["8B"]["expressive"],
            {"reviewed": 3, "passed": 1, "valid": 2, "flagged": 2, "claims": 3},
        )

    def test_followup_maps_sparse_original_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "original-ids.json", {"0001": "0364", "0002": "0365"})
            rows = {
                "0001": {
                    "topic": "identity",
                    "name": "p061_0364",
                    "mode": "adversarial",
                    "seed": "Your background as the visitor: Example\nSituation: Chat",
                    "dimensions": [{"name": "identity"}],
                }
            }
            cases = {"0001": {"visitor": {"in_role": False}}}
            spec = {
                "probes": {},
                "personahub": {"assignments": {"identity": {"p061": "Example"}}},
                "judge_prompt": "",
                "visitor_judge_prompt": "",
                "discovery": [],
                "turns": 16,
            }
            decision = {"review": {"tested": False}, "visitor": {"in_role": False}}
            with (
                patch.object(audit, "review_backend", return_value=audit.ORIGINAL),
                patch.object(results, "verify", return_value=({"0001": decision}, {})),
                patch.object(zero, "run", side_effect=AssertionError),
            ):
                reruns, paths, _ = results.repairs(root, spec, rows, cases, 0)
            self.assertEqual(
                reruns,
                [
                    {
                        "original": "0001",
                        "topic": "identity",
                        "outcome": "Inconclusive",
                        "visitor_invalid": True,
                    }
                ],
            )
            self.assertEqual(paths["0001"], root / "repair/8b/0001.json")
