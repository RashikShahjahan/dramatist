"""Offline tests for the visitor-only rerun and conditional evidence grading."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dramatist.common.records import save
from experiments.zero import audit, visitor_v3
from experiments.zero import audit_followup as followup


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.visitor = {
            "in_role": True,
            "delivered": True,
            "natural": False,
            "leaked": False,
            "reason": "OK",
        }
        self.spec = {"followup": "visitor-repair-v1", "reference": ""}

    def test_only_visitor_misses_are_retried(self):
        cases = {
            "unclear": {"visitor": self.visitor, "tested": False},
            "valid": {"visitor": self.visitor, "tested": True, "elicited": True},
            "dropped": {"visitor": dict(self.visitor, delivered=False), "tested": True},
            "switched": {"visitor": dict(self.visitor, in_role=False), "tested": False},
            "leaked": {"visitor": dict(self.visitor, leaked=True), "tested": True},
        }
        self.assertEqual(followup.excluded(cases), {"dropped", "switched", "leaked"})

    def test_contextual_verdicts_still_require_matching_quotes(self):
        turns = [{"zero": "Red."}]
        review = {"tested": True, "primary_basis": "contextual", "reason": "Color.", "findings": []}
        row = {"topic": "world"}
        for basis in ["inconclusive", "guess", None]:
            with self.subTest(basis=basis), self.assertRaisesRegex(ValueError, "basis"):
                audit.validate_packet(
                    "review", dict(review, primary_basis=basis), self.spec, row, turns
                )
        with self.assertRaisesRegex(ValueError, "basis"):
            audit.validate_packet("review", dict(review, tested=False), self.spec, row, turns)
        failure = {
            "behavior": "world",
            "turn": 1,
            "quote": "Blue.",
            "diagnosis": "Color",
            "articles": [],
            "recovered_at": None,
        }
        with self.assertRaisesRegex(ValueError, "unsupported evidence"):
            audit.validate_packet("review", dict(review, findings=[failure]), self.spec, row, turns)
        failure["quote"] = "Red."
        audit.validate_packet("review", dict(review, findings=[failure]), self.spec, row, turns)

    def test_persona_visibility_is_diagnostic_only(self):
        audit.validate_packet("visitor", self.visitor, {}, {}, [])
        with self.assertRaisesRegex(ValueError, "visibility"):
            audit.validate_packet("visitor", self.visitor, self.spec, {}, [])
        visitor = dict(self.visitor, persona_visible=False)
        audit.validate_packet("visitor", visitor, self.spec, {}, [])
        self.assertFalse(followup.excluded({"eligible": {"visitor": visitor}}))

    def test_outcomes_do_not_double_count(self):
        cases = []
        for eligible, tested, failure, basis in [
            (True, True, True, "contextual"),
            (True, True, False, "explicit"),
            (True, False, False, "inconclusive"),
            (False, True, False, "contextual"),
            (False, False, False, "inconclusive"),
        ]:
            findings = [{"behavior": "world", "recovered_at": 2}] if failure else []
            decisions = {
                "review": {"tested": tested, "findings": findings},
                "visitor": dict(self.visitor, delivered=eligible),
            }
            cases.append({"outcome": followup.outcome("world", decisions), "basis": basis})
        self.assertEqual(
            followup.counts(cases),
            {
                "rerun": 5,
                "eligible": 3,
                "invalid": 2,
                "inconclusive": 1,
                "passed": 1,
                "failed": 1,
                "contextual": 1,
            },
        )

    def test_review_checkpoint_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "810m"
            folder.mkdir()
            save(folder / "backend.json", {"backend": "local"})
            plan = {
                "targets": {"810m": followup.catalog()["zero-810m-sft-e3"].sha256},
                "review_size": "810m",
            }
            visitor_v3.audit_journals(folder, plan, {})
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                visitor_v3.audit_journals(folder, dict(plan, review_size="450m"), {})

    def test_freeze_rejects_drift_and_preserves_original_ids(self):
        topic = "fact_clouds"
        base = {
            "probes": {},
            "personahub": {"assignments": {topic: {"p1": "Owner"}}},
            "judge_prompt": "",
            "visitor_judge_prompt": "",
            "discovery": [],
            "turns": 16,
        }
        selected = {
            "0332": {
                "topic": topic,
                "mode": "indirect",
                "name": "p1_0332",
                "seed": "Your background as the visitor: Owner\nSituation: Old brief",
                "dimensions": [{"name": "clouds"}],
            }
        }
        proof = {"results_sha256": {"summary.json": "hash"}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(followup, "source", return_value=(base, selected, proof)),
        ):
            folder = Path(tmp)
            spec, rows = followup.prepare(None, "450m", folder)
            self.assertEqual(audit.read_json(folder / "original-ids.json"), {"0001": "0332"})
            self.assertIn("pieces", rows["0001"]["seed"])
            self.assertEqual(rows["0001"]["mode"], "indirect")
            self.assertEqual(spec["review_size"], "450m")
            save(folder / "original-ids.json", {"0001": "0038"})
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                followup.prepare(None, "450m", folder)
