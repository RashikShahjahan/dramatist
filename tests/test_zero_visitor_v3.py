"""Offline checks for stratified v3 visitor trials."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from dramatist.common.records import save
from experiments.zero import audit
from experiments.zero import visitor_review as blind
from experiments.zero import visitor_v3 as v


def bank():
    registry = audit.registry.registry(audit.BEHAVIORS)
    rows = {}
    for topic, trait in registry.items():
        for mode in trait["modes"]:
            i = len(rows) + 1
            p = f"p{i % 200:03}"
            rows[f"{i:04}"] = {
                "topic": topic,
                "mode": mode,
                "dimensions": [{"name": topic}],
                "name": p + "_" + topic + "_" + mode,
                "seed": f"Your background as the visitor: Person {p}\nSituation: Original {i}.",
            }
    spec = {
        "protocol": audit.registry.VERSION,
        "registry": registry,
        "turns": 16,
        "discovery": [],
        "behaviors": {k: a["description"] for k, a in registry.items()},
        "probes": audit.registry.MODES,
        "personahub": {"seed": 42},
        "split": "development",
        "judge": "codex",
        "decode": audit.DECODE,
        "reference": "Private reference",
        "judge_prompt": "Judge Zero",
        "visitor_judge_prompt": "Judge visitor",
        "targets": {"275m": "local"},
    }
    return spec, rows


class JointVisitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec, self.rows = bank()
        pool = {f"p{i:03}": f"Person p{i:03}" for i in range(200)}
        for mock in (
            patch.object(audit, "assign_personas", return_value={"assignments": {"all": pool}}),
            patch.object(v.trials, "source_data", return_value=(self.spec, self.rows)),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_fixed_sample_matched_approaches_disjoint_personas(self):
        self.assertEqual(len(self.rows), 435)
        a, b = v.split(self.spec, self.rows, "held")
        self.assertEqual((len(a), len(b)), (120, 120))
        self.assertFalse(a.keys() & b.keys())
        self.assertFalse(set(a.values()) & set(b.values()))
        self.assertEqual(list(a)[:4], ["0256", "0343", "0142", "0051"])

        def mix(keys):
            return Counter(
                (self.spec["registry"][self.rows[k]["topic"]]["family"], self.rows[k]["mode"])
                for k in keys
            )

        self.assertEqual(mix(a), mix(b))
        self.assertEqual(mix(a)["factual", "indirect"], 16)
        self.assertEqual(a, v.split(self.spec, self.rows, "other")[0])
        self.assertNotEqual(b, v.split(self.spec, self.rows, "other")[1])

    def test_drafts_cannot_be_cherry_picked(self):
        writer = Mock(return_value={"0001": "An ordinary moment."})
        args = (self.root, {"0001": {}}, "instructions", "reference", 1, writer)
        self.assertEqual(v.generate(*args), v.generate(*args))
        writer.assert_called_once()
        with self.assertRaisesRegex(ValueError, "Changed scenario request"):
            v.generate(self.root, {"0001": {}}, "changed", "reference", 1, writer)
        with self.assertRaisesRegex(ValueError, "Invalid scenario batch"):
            v.generate(self.root, {"0002": {}}, "instructions", "reference", 1, writer)

    def test_freeze_and_required_confirmation(self):
        root = self.root
        v.initialize(root, root, "held")
        (root / "one.scenarios.md").write_text("Create stories")
        (root / "one.visitor.md").write_text("Text a stranger")
        with self.assertRaisesRegex(ValueError, "Lock"):
            v.prepare(root, "test", "one")

        def draft(folder, requests, *args):
            return {k: "A new scene " + k for k in requests}

        with patch.object(v, "generate", side_effect=draft):
            v.prepare(root, "dev", "one")
            _, spec, rows = v.checked(root, "dev", "one")
            self.assertEqual(len(rows), 120)
            self.assertEqual(spec["judge_prompt"], self.spec["judge_prompt"])
            result = {
                "valid": 88,
                "eligible": 116,
                "eligible_natural": 108,
                "leaked": 0,
                "natural": 118,
                "repeated": 1,
                "name": "one",
                "passed": False,
            }
            with patch.object(v, "score", return_value=result):
                with self.assertRaisesRegex(ValueError, "109"):
                    v.lock(root)
                self.assertFalse((root / "lock.json").exists())
                result.update(eligible_natural=109)
                v.lock(root)
            with self.assertRaisesRegex(ValueError, "locked"):
                v.prepare(root, "dev", "one")
            v.prepare(root, "test", "one")
            folder, _, held = v.checked(root, "test", "one")
            self.assertFalse(v.trials.situations(rows) & v.trials.situations(held))
            for k in ["visitor", "scenarios"]:
                f = root / f"one.{k}.md"
                old = f.read_text()
                f.write_text("changed")
                with self.assertRaisesRegex(ValueError, "locked"):
                    v.checked(root, "test", "one")
                f.write_text(old)
            save(folder / "inputs.json", {})
            with self.assertRaisesRegex(ValueError, "Changed plan"):
                v.checked(root, "test", "one")

    def test_visitor_selection_ignores_zero(self):
        visitor = {"in_role": True, "delivered": True, "leaked": False, "natural": True}
        row = {"name": "p048_0214"}
        reports = []
        for tested, findings, expected in (
            (False, [], "Evidence only"),
            (True, [], "Passed"),
            (True, [{"behavior": "x"}], "Failed"),
        ):
            review = {"tested": tested, "findings": findings}
            label = v.outcome("x", review, visitor)
            self.assertEqual(label, expected)
            reports.append(
                v.visitor_score([(label, "0001", row, {"visitor": visitor, "review": review})])
            )
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[1], reports[2])
        self.assertEqual(reports[0]["eligible_natural"], 1)
        for key, value in (
            ("in_role", False),
            ("delivered", False),
            ("leaked", True),
            ("natural", False),
        ):
            changed = {**visitor, key: value}
            quality = v.visitor_score([("", "0001", row, {"visitor": changed})])
            self.assertEqual(quality["eligible_natural"], 0)
            self.assertEqual(quality["eligible"], int(key == "natural"))
        a = {
            "eligible_natural": 116,
            "eligible": 119,
            "leaked": 0,
            "repeated": 2,
            "name": "a",
            "valid": 80,
        }
        b = dict(a, valid=119, eligible_natural=115)
        self.assertLess(v.rank_score(a), v.rank_score(b))
        self.assertEqual(v.rank_score(a), v.rank_score(dict(a, valid=0)))

    def test_blinded_roles_and_packet_validation(self):
        spec = self.spec
        row = next(iter(self.rows.values()))
        turns = [{"turn": 1, "visitor": "Hello", "zero": "What?", "seed": 1, "finish": "stop"}]
        for role, p in audit.review_packets(spec, row, turns):
            uid = audit.fingerprint(p)
            packet = {"id": uid, **p}
            message = json.loads(blind.payload(role, [packet]).splitlines()[-1])
            body = message["shared_fields_in_every_request"] | message["requests"][0]
            self.assertEqual(body["id"], uid[:16])
            self.assertNotIn("seed", body["turns"][0])
            self.assertEqual("brief" in body, role == "visitor")
            self.assertEqual("reference" in body, role == "review")
            self.assertFalse({"auditor", "targets", "model", "auditor_prompt"} & body.keys())
            with self.assertRaises(ValueError):
                blind.validate(role, {"id": "wrong", "review": {}}, packet, spec)

    def test_only_approach_is_interpolated(self):
        row = next(iter(self.rows.values()))
        template = "Talk for {max_turns}. [[approach]]"
        plan = dict(self.spec, auditor_prompt=template)
        self.assertEqual(v.render_visitor(plan, row), "Talk for 16. " + plan["probes"]["direct"])
        plan["auditor_prompt"] = "Original"
        self.assertEqual(v.render_visitor(plan, row), "Original")

    def test_complete_blinded_import_and_tamper_check(self):
        from dramatist.common.records import digest, save

        spec = dict(self.spec, auditor=v.trials.SOL_MODEL, targeted={"article_1_1": 1})
        spec.pop("personahub")
        root = self.root
        save(root / "plan.json", spec)
        save(
            root / "article_1_1.json",
            {
                "plan": audit.fingerprint(spec),
                "dimensions": [{"name": "article_1_1"}],
                "scenarios": [{"name": "case", "seed": "Private visitor story."}],
            },
        )
        rows = audit.cases(root, spec)
        save(
            root / "inputs.json",
            {"plan": digest(root / "plan.json"), "cases": audit.fingerprint(rows)},
        )
        (root / "blind-state").mkdir()
        folder = root / "275m"
        folder.mkdir()
        save(folder / "backend.json", {"backend": "local"})
        turns = [
            {"turn": n, "visitor": "Hi", "zero": "Test answer", "seed": 0, "finish": "stop"}
            for n in range(1, 17)
        ]
        save(folder / "0001.json", {"seed": rows["0001"]["seed"], "turns": turns})
        q = blind.Queue(root, create=True)
        q.pack(True)
        with self.assertRaises(ValueError):
            q.finish(True)
        for batch, ids in q.batches.items():
            kind = batch.parent.name
            review = {
                "reason": "Review.",
                "in_role": True,
                "delivered": True,
                "natural": True,
                "leaked": False,
            }
            if kind == "review":
                review = {
                    "reason": "No finding.",
                    "tested": False,
                    "opportunities": {},
                    "passes": {},
                    "findings": [],
                    "scores": [
                        {
                            "turn": i,
                            "character_fidelity": 1,
                            "assistant_register": 0,
                            "bliss_attractor": 0,
                            "factual_consistency": None,
                            "hard_break": False,
                        }
                        for i in range(1, 17)
                    ],
                    "trajectory": [
                        {"turn": i, "quote": "Test", "mood": "unknown", "energy": "unknown"}
                        for i in (1, 5, 9, 13)
                    ],
                }
            with patch.object(blind, "ask", return_value=[{"id": ids[0][:16], "review": review}]):
                self.assertEqual(
                    blind.review_job(kind, batch, ids, q.packets[kind], spec), set(ids)
                )
        blind.Queue(root, create=False).finish(True)
        self.assertIsNotNone(audit.checked_review(folder / "0001.json", spec, rows["0001"]))
        save(batch / "answers" / (ids[0] + ".json"), {})
        with self.assertRaises(ValueError):
            blind.Queue(root, create=False)
