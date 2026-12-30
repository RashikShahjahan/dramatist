"""Offline checks for the combined Zero radar."""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.zero import audit_radar
from experiments.zero.audit_radar_update import matched_counts, merge, publish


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

    def test_preview_has_plot_and_pooled_scores_without_javascript(self):
        families = ("constitutional", "cognitive", "expressive", "emotional")
        traits = {f"trait_{k}": {"family": k} for k in families}
        stats = {key: {"reviewed": 1, "valid": 1} for key in traits}
        stats["trait_expressive"] = {"reviewed": 16, "valid": 16, "valid_elicited": 3}
        chart = audit_radar.render(traits, {"810m": {"by_topic": stats}})
        preview, controls = chart.split('<div id="radar-interactive" hidden>')
        self.assertNotIn("template-link", preview)
        self.assertIn("<polygon ", preview)
        self.assertIn("81.3%<small>13/16</small>", preview)
        self.assertIn("84.2%<small>16/19</small>", preview.split("<tfoot>")[1])
        self.assertIn("<script>", controls)
        stats["trait_emotional"]["valid"] = 0
        chart = audit_radar.render(traits, {"810m": {"by_topic": stats}})
        self.assertNotIn("<polygon ", chart.split("<script>")[0])
        self.assertIn("<td>—</td>", chart)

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

    def test_published_charts_share_cases_even_when_model_coverage_is_equal(self):
        traits = {key: {"family": "cognitive"} for key in ("curiosity", "updating")}
        passed = {"topic": "curiosity", "verdict": "passed", "claims": 0}
        failed = dict(passed, verdict="failed", claims=2)
        unclear = dict(passed, verdict="inconclusive", claims=3)
        summaries = {
            "275m": {"cases": {"1": passed, "2": failed, "3": unclear}},
            "810m": {"cases": {"1": failed, "2": unclear, "3": passed}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            charts = [runs / "zero-v3-radar.html"]
            for size, summary in summaries.items():
                summary["cases"]["3"] = dict(summary["cases"]["3"], topic="updating")
                summary["fact_checks"] = {}
                root = runs / f"zero-v3-conversation-full-{size}" / size
                root.mkdir(parents=True)
                charts.append(root / "radar.html")
            publish(runs, traits, summaries)
            self.assertEqual(json.loads((runs / "zero-v3-radar.json").read_text()), summaries)
            for path in charts:
                data = json.loads(path.read_text().split("hasFlags} = ")[1].split(";\n")[0])
                self.assertEqual(
                    data["matched"],
                    {"models": 2, "total": 3, "included": 1, "scheduled": 2, "traits": 1},
                )
                self.assertNotIn("updating", data["groups"]["cognitive"]["General"])
                for size, result in data["results"].items():
                    self.assertEqual(result["curiosity"], result["cognitive"])
                    failure = int(size == "810M")
                    self.assertEqual(
                        result["cognitive"],
                        {
                            "valid": 1,
                            "reviewed": 1,
                            "passed": 1 - failure,
                            "flagged": failure,
                            "claims": 2 * failure,
                        },
                    )

    def test_matching_rejects_changed_assignments_and_empty_intersections(self):
        row = {"topic": "curiosity", "verdict": "passed"}
        for cases in [
            {"2": row},
            {"1": dict(row, topic="updating")},
            {"1": dict(row, verdict="unknown")},
            {"1": dict(row, verdict="inconclusive")},
        ]:
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                matched_counts({"275m": {"cases": {"1": row}}, "810m": {"cases": cases}})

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
