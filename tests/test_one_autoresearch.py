"""Campaign controller and scoring tests run without Metal or a model download."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.one.autoresearch import campaign
from experiments.one.autoresearch.fixtures import fixture, signature
from experiments.one.autoresearch.scoring import compare_probe, score
from tests.test_one_sft import byte_codec


def run_result(seconds, steps=4, peak=100):
    rows = [
        {
            "step": i,
            "calls": 10,
            "seconds": seconds if i > 1 else 999,
            "targets": 42,
            "loss": 2,
            "lr": 0.00005,
            "digest": str(i),
            "moments": [0.1],
            "peak": peak,
        }
        for i in range(1, steps + 1)
    ]
    return {
        "device": "test",
        "rows": rows,
        "validation": 2,
        "validation_digest": "val",
        "swap_growth": 0,
        "reload": steps == 4,
    }


class ComparisonTests(unittest.TestCase):
    def test_fixed_work_masks_and_seed(self):
        codec = byte_codec()
        a = fixture(codec, 77)
        self.assertEqual(signature(a), signature(fixture(codec, 77)))
        b = fixture(codec, 78)
        self.assertNotEqual(signature(a), signature(b))
        for ids, pos in (a, b):
            self.assertEqual(len(ids), 65536)
            self.assertEqual(ids[pos[-1] + 1], codec.end)
            self.assertTrue(np.all(np.diff(pos) > 0))
        self.assertGreater(a[1][0], 12000)
        self.assertLess(b[1][0], 12000)

    def test_cold_step_excluded_and_both_orders_required(self):
        a, b = run_result(100), run_result(90)
        self.assertEqual(score([a, b, b, a])["verdict"], "keep")
        self.assertEqual(score([a, b, run_result(99), a])["verdict"], "reject")
        self.assertEqual(score([a, b, b, run_result(120)])["verdict"], "reject")
        b["swap_growth"] = 300 * 2**20
        self.assertEqual(score([a, b, b, a])["verdict"], "reject")
        b = run_result(100, peak=80)
        self.assertEqual(score([a, b, b, a])["verdict"], "memory")

    def test_reject_shortcut_or_drift(self):
        a = run_result(10)
        for field, changed in [
            ("digest", "other"),
            ("moments", [0.2]),
            ("targets", 18),
            ("calls", 9),
            ("loss", float("nan")),
            ("lr", 0.0),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                b = run_result(5)
                b["rows"][-1][field] = changed
                score([a, b, b, a])
        b = run_result(5)
        b["reload"] = False
        with self.assertRaisesRegex(ValueError, "reload"):
            score([a, b, b, a])

    def test_probe_detects_wrong_gradient_with_equal_norm(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.npz", Path(folder) / "b.npz"
            np.savez(a, **{"0/grad/x": [1, 2]})
            np.savez(b, **{"0/grad/x": [2, 1]})
            with self.assertRaisesRegex(ValueError, "grad/x"):
                compare_probe(a, b)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "campaign"
        self.enterContext(patch.object(campaign, "protocol", return_value={"fixed": True}))
        campaign.init(self.root, 60)
        self.path = self.root / "candidate.py"
        self.path.write_text(self.path.read_text() + "\n# candidate\n")

    def job(self, name):
        return campaign.run(
            self.root,
            SimpleNamespace(
                job=name, hypothesis="test", prediction="test", kind="delta", length=512
            ),
        )

    def test_stale_profile_cannot_unlock_trial(self):
        with patch.object(campaign, "evaluate", return_value={"verdict": "profiled"}):
            self.job("profile")
        self.path.write_text("# new candidate")
        with self.assertRaisesRegex(ValueError, "profiled"):
            self.job("screen")
        with (
            patch.object(campaign, "protocol", return_value={}),
            self.assertRaisesRegex(ValueError, "environment"),
        ):
            self.job("check")

    def test_failure_preserves_source_and_leader(self):
        with (
            patch.object(campaign, "evaluate", side_effect=ValueError("crash")),
            self.assertRaisesRegex(ValueError, "crash"),
        ):
            self.job("check")
        records = campaign.history(self.root)
        self.assertEqual(records[0]["verdict"], "failed")
        self.assertEqual(campaign.leader(self.root, records), campaign.BASELINE)
        trial = self.root / "trials" / records[0]["id"]
        self.assertEqual((trial / "candidate.py").read_bytes(), self.path.read_bytes())

    def test_controller_promotes_only_after_matching_screen_and_confirmation(self):
        def worker(trial, plan, name, job, source, output, seed, **opts):
            if job == "check":
                np.savez(
                    output.with_suffix(".npz"),
                    **{
                        f"0/{k}": [1]
                        for k in ("hidden", "suffix", "loss", "grad", "update", "adam")
                    },
                )
            elif job == "profile":
                return {
                    "device": "test",
                    "kind": "delta",
                    "length": 512,
                    "norms": {"a": 1},
                    "seconds": 10,
                    "value": 1,
                    "peak": 1,
                }
            else:
                return run_result(
                    10 if source == campaign.BASELINE else 8, 2 if job == "screen" else 4
                )

        with patch.object(campaign, "run_worker", side_effect=worker):
            self.assertEqual(self.job("profile")["verdict"], "profiled")
            with self.assertRaisesRegex(ValueError, "promising"):
                self.job("confirm")
            self.assertEqual(self.job("screen")["verdict"], "promising")
            self.assertEqual(
                campaign.leader(self.root, campaign.history(self.root)), campaign.BASELINE
            )
            self.assertEqual(self.job("confirm")["verdict"], "keep")
        leader = campaign.leader(self.root, campaign.history(self.root))
        self.assertEqual(leader.read_bytes(), self.path.read_bytes())
        leader.write_text("# changed")
        with self.assertRaisesRegex(ValueError, "Leader source changed"):
            campaign.leader(self.root, campaign.history(self.root))

    def test_low_space_blocks_gpu_launch(self):
        with (
            patch.object(campaign, "health", return_value=(3 * 2**30, 0, False)),
            patch.object(campaign.subprocess, "Popen") as launch,
            self.assertRaisesRegex(ValueError, "GiB"),
        ):
            campaign.run_worker(self.root, {}, "a", "screen", None, self.path, 42)
        launch.assert_not_called()
