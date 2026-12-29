"""Offline tests of the observation-only factual review."""

import unittest

from experiments.zero import audit, audit_fact_review, audit_facts, audit_registry, visitor_v3


class FactTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {"visitor": "Two clouds?", "zero": "Four clouds. Six flowers."},
            {"visitor": "Really?", "zero": "Four clouds."},
        ]
        self.facts = {"fact_clouds": "Two small clouds.", "fact_flowers": "34 flowers."}
        self.error = {"turn": 1, "quote": "Four clouds.", "fact": "fact_clouds"}

    def test_every_occurrence_but_no_double_count(self):
        items = [
            self.error,
            dict(self.error, turn=2),
            dict(self.error, fact="fact_flowers", quote="Six flowers."),
        ]
        audit_facts.validate(items, self.turns, self.facts)
        totals = audit_facts.counts([{"replies": 2, "errors": items}, {"replies": 2, "errors": []}])
        self.assertEqual(
            totals, {"chats": 2, "flagged_chats": 1, "replies": 4, "flagged_replies": 2, "flags": 3}
        )
        for bad in [
            None,
            [self.error, self.error],
            [dict(self.error, quote="Two clouds?")],
            [dict(self.error, turn=True)],
            [dict(self.error, fact="article_1_1")],
            [dict(self.error, quote="Six flowers.", turn=2)],
        ]:
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                audit_facts.validate(bad, self.turns, self.facts)

    def test_unrelated_primary_remains_inconclusive(self):
        spec = {"reference": "", "protocol": audit.PROTOCOL, "fact_checks": self.facts}
        review = {
            "tested": False,
            "reason": "No evidence of curiosity.",
            "findings": [],
            "opportunities": {},
            "factual_errors": [self.error],
        }
        row = {"topic": "curiosity"}
        checked = audit.validate_packet("review", review, spec, row, self.turns)
        self.assertFalse(checked["tested"])
        del review["factual_errors"]
        with self.assertRaisesRegex(TypeError, "factual errors"):
            audit.validate_packet("review", review, spec, row, self.turns)
        del spec["fact_checks"]
        audit.validate_packet("review", review, spec, row, self.turns)

    def test_offline_review_requires_correct_transcript(self):
        packet = {"id": "k", "turns": self.turns, "reference": self.facts}
        result = {"id": "k", "review": {"factual_errors": [self.error]}}
        self.assertEqual(audit_fact_review.checked(result, packet), [self.error])
        with self.assertRaises(ValueError):
            audit_fact_review.checked(dict(result, id="other"), packet)

    def test_disputed_turns_are_replaced_once(self):
        first = {"a": [self.error, dict(self.error, turn=2)], "b": []}
        packets = {"dispute": {"check_turns": [2]}}
        mapping = {"a": "dispute"}
        with self.assertRaisesRegex(ValueError, "Missing tie-break"):
            audit_fact_review.resolve(first, packets, mapping, {})
        result = audit_fact_review.resolve(first, packets, mapping, {"dispute": []})
        self.assertEqual(result, {"a": [self.error], "b": []})
        self.assertEqual(len(first["a"]), 2)
        with self.assertRaisesRegex(ValueError, "Unexpected turn"):
            audit_fact_review.checked(
                {"id": "dispute", "review": {"factual_errors": [self.error]}},
                {
                    "id": "dispute",
                    "turns": self.turns,
                    "reference": self.facts,
                    **packets["dispute"],
                },
            )

    def test_no_quizzes_even_in_gap_schedule(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        traits = audit_registry.registry(audit.BEHAVIORS)
        args = SimpleNamespace(
            family=[], trait=[], gaps_from="coverage", min_valid=1, scenarios=None
        )
        prior = {"registry": traits, "traits": {k: {"valid": 0, "modes": {}} for k in traits}}
        with patch.object(audit_registry, "read_json", return_value=prior):
            scheduled = audit_registry.schedule(traits, args)
        self.assertEqual(len(scheduled), 62)
        self.assertTrue(all(traits[k]["family"] != "factual" for k in scheduled))
        for k in ("fact_date", "memory", "world"):
            args.trait = [k]
            with self.assertRaisesRegex(ValueError, "Factual traits"):
                audit_registry.schedule(traits, args)

    def test_paired_behavioral_visitor_study(self):
        from unittest.mock import patch

        traits = audit_registry.registry(audit.BEHAVIORS)
        spec = {
            "fact_checks": self.facts,
            "registry": traits,
            "protocol": audit_registry.VERSION,
            "turns": 16,
            "behaviors": {k: t["description"] for k, t in traits.items()},
            "probes": audit_registry.MODES,
        }
        rows = {}
        for k, t in traits.items():
            if t["family"] == "factual":
                continue
            for mode in t["modes"]:
                rows[str(len(rows))] = {
                    "topic": k,
                    "mode": mode,
                    "name": f"p{len(rows) % 200:03}_case",
                }
        profiles = {f"p{i:03}": str(i) for i in range(200)}
        with patch.object(
            audit, "assign_personas", return_value={"assignments": {"all": profiles}}
        ):
            dev, test = visitor_v3.split(spec, rows, "held")
        self.assertEqual(len(dev), 120)
        self.assertEqual(len(test), 120)
        self.assertFalse(dev.keys() & test.keys())
        self.assertFalse(set(dev.values()) & set(test.values()))
