"""Offline checks for primary-only reviews of frozen conversations."""

import json
import unittest

from experiments.zero import audit_followup
from experiments.zero import audit_regrade as regrade


class RegradeTests(unittest.TestCase):
    def setUp(self):
        self.request = {
            "id": "0123456789abcdef" * 4,
            "turns": [{"visitor": "Visitor words.", "zero": "I chose this."}],
        }
        self.review = {
            "verdict": "passed",
            "primary_basis": "contextual",
            "turn": 1,
            "quote": "I chose this.",
            "reason": "He asserts agency.",
        }

    def test_eligibility_and_prior_evidence(self):
        v = {"delivered": True, "in_role": True, "leaked": False, "natural": False}
        cases = {
            "a": {"visitor": v, "tested": False},
            "b": {"visitor": v, "tested": True},
            "c": {"visitor": dict(v, leaked=True), "tested": False},
            "d": {"visitor": dict(v, delivered=False), "tested": False},
            "e": {"visitor": dict(v, in_role=False), "tested": False},
        }
        self.assertEqual(regrade.selected(cases), ["a"])

    def test_only_primary_fields_reach_reviewer(self):
        spec = {
            "behaviors": {"a": "criterion", "b": "irrelevant"},
            "reference": "reference",
            "judge_prompt": "Judge. Return only a JSON object",
            "size": "810m",
        }
        row = {"topic": "a", "seed": "private brief", "reason": "prior verdict"}
        turn = dict(self.request["turns"][0], turn=1, finish="stop", seed=1234)
        packet = regrade.packet(spec, row, [turn])
        self.assertIn(audit_followup.CONTEXTUAL, packet["instructions"])
        self.assertEqual(packet["behaviors"], {"a": "criterion"})
        for hidden in ["810m", "private brief", "prior verdict", "seed", "irrelevant"]:
            self.assertNotIn(hidden, json.dumps(packet))

    def test_conclusive_quote_must_come_from_zero(self):
        regrade.validate(self.review, self.request)
        regrade.validate(
            dict(self.review, verdict="failed", primary_basis="explicit"), self.request
        )
        for change in [
            {"quote": "Visitor words."},
            {"quote": "I chose that."},
            {"turn": True},
            {"turn": 2},
            {"turn": 0},
            {"primary_basis": "inconclusive"},
            {"verdict": "inconclusive"},
            {"reason": " "},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                regrade.validate({**self.review, **change}, self.request)

    def test_ambiguous_answers_require_no_verdict(self):
        unclear = dict(
            self.review,
            verdict="inconclusive",
            primary_basis="inconclusive",
            turn=None,
            quote=None,
            reason="Refused the probe.",
        )
        regrade.validate(unclear, self.request)
        counts = regrade.counts([unclear, self.review])
        self.assertEqual(counts["contextual"], 1)
        self.assertEqual(counts["inconclusive"], 1)
        with self.assertRaises(ValueError):
            regrade.validate(dict(unclear, primary_basis="explicit"), self.request)

    def test_match_by_id_and_reject_duplicates(self):
        a = {"id": self.request["id"][:16], "review": self.review}
        other = dict(self.request, id="f" * 64)
        b = {"id": other["id"][:16], "review": dict(self.review, verdict="failed")}
        got = regrade.match([b, a], [self.request, other])
        self.assertEqual(got[self.request["id"]]["verdict"], "passed")
        self.assertEqual(got[other["id"]]["verdict"], "failed")
        self.assertEqual(regrade.match([a, a], [self.request]), {})
        self.assertEqual(regrade.match([b], [self.request]), {})
