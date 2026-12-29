"""Offline checks for the combined Zero radar."""

import json
import unittest

from experiments.zero import audit_radar
from experiments.zero.audit_radar_update import merge


class CombinedRadarTests(unittest.TestCase):
    def setUp(self):
        visitor = {"in_role": True, "delivered": True, "leaked": False}
        case = {"topic": "fact_date", "visitor": visitor, "tested": True, "elicited": False}
        excluded = dict(visitor, delivered=False)
        self.cases = {
            "1": case,
            "2": dict(case, elicited=True),
            "3": dict(case, visitor=excluded),
            "4": dict(case, visitor=excluded, tested=False, elicited=None),
            "5": dict(case, tested=False, elicited=None),
            "6": dict(case, topic="fact_name", tested=False, elicited=None),
        }
        self.retries = [
            {"original": "3", "topic": "fact_date", "outcome": "Failed"},
            {"original": "4", "topic": "fact_date", "outcome": "Inconclusive"},
        ]
        self.regrades = [
            {"case": "5", "topic": "fact_date", "verdict": "passed"},
            {"case": "6", "topic": "fact_name", "verdict": "inconclusive"},
        ]

    def test_replacements_count_once(self):
        result = merge(self.cases, self.retries, self.regrades)
        self.assertEqual(result["cases"]["3"]["verdict"], "failed")
        self.assertEqual(result["cases"]["4"]["source"], "rerun")
        self.assertEqual(result["cases"]["5"]["source"], "regrade")
        self.assertEqual(result["cases"]["2"]["source"], "original")
        traits = {key: {"family": "factual"} for key in result["by_topic"]}
        chart = audit_radar.render(traits, {"275m": result}, followup=True)
        self.assertIn('"factual": {"passed": 2, "valid": 4, "reviewed": 6}', chart)
        self.assertIn('"fact_name": {"passed": 0, "valid": 0, "reviewed": 1}', chart)
        self.assertNotIn('"visitor"', chart)

    def test_behavioral_followup_omits_factual_axis(self):
        traits = {"curiosity": {"family": "cognitive"}}
        stats = {"reviewed": 4, "valid": 3, "valid_elicited": 1}
        chart = audit_radar.render(
            traits, {"810m": {"by_topic": {"curiosity": stats}}}, followup=True
        )
        self.assertNotIn('"factual":', chart)
        self.assertIn('"cognitive": {"passed": 2, "valid": 3, "reviewed": 4}', chart)

    def test_flagged_chats_include_inconclusive_and_count_repeats_separately(self):
        traits = {key: {"family": "cognitive"} for key in ("curiosity", "updating")}
        stats = {
            "curiosity": {
                "reviewed": 2,
                "valid": 0,
                "valid_elicited": 0,
                "flagged": 1,
                "claims": 3,
            },
            "updating": {"reviewed": 1, "valid": 1, "valid_elicited": 0, "flagged": 1, "claims": 1},
        }
        summary = {"by_topic": stats, "fact_checks": {}, "cases": {"private": "sensitive"}}
        chart = audit_radar.render(traits, {"810m": summary}, followup=True)
        self.assertNotIn("sensitive", chart)
        data = json.loads(chart.split("hasFlags} = ")[1].split(";\n")[0])
        self.assertTrue(data["hasFlags"])
        self.assertEqual(
            data["results"]["810M"]["cognitive"],
            {"passed": 1, "valid": 1, "reviewed": 3, "flagged": 2, "claims": 4},
        )
        stats["updating"]["flagged"] = 2
        with self.assertRaisesRegex(ValueError, "Inconsistent factual flags"):
            audit_radar.render(traits, {"810m": summary}, followup=True)

    def test_mismatched_inputs_are_rejected(self):
        for retries, graded in [
            (self.retries[:-1], self.regrades),
            (self.retries * 2, self.regrades),
            (self.retries, self.regrades * 2),
            (self.retries, self.regrades[:-1]),
            (self.retries, [dict(self.regrades[0], case="3"), self.regrades[1]]),
            (self.retries, [dict(self.regrades[0], topic="other"), self.regrades[1]]),
            (self.retries, [dict(self.regrades[0], verdict="invalid"), self.regrades[1]]),
        ]:
            with self.subTest(retries=retries, graded=graded), self.assertRaises(ValueError):
                merge(self.cases, retries, graded)
