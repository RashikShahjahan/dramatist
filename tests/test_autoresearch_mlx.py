"""Exercise the research worker on Metal without cached base weights."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from experiments.one.autoresearch import campaign, worker
from experiments.one.autoresearch.scoring import compare_probe
from tests.test_one_sft import byte_codec


class ResearchMetalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(mx.set_memory_limit, mx.set_memory_limit(5 * 2**30))
        self.addCleanup(mx.set_cache_limit, mx.set_cache_limit(512 * 2**20))

    def test_probe_and_causal_failure(self):
        a, b = self.root / "a.npz", self.root / "b.npz"
        worker.probe(None, 71, a)
        worker.probe(worker.implementation(str(campaign.BASELINE)), 71, b)
        compare_probe(a, b)
        with self.assertRaisesRegex(ValueError, "causal prefix"):
            worker.probe(lambda layer, x: x + x[:, -1:], 71, b)

    def test_four_updates_and_real_checkpoint_roundtrip(self):
        model = worker.tiny()
        worker.prepare_model(model)
        source = self.root
        (source / "config.json").write_text(json.dumps(asdict(model.args)))
        (source / "tokenizer_config.json").write_text("{}")
        byte_codec().tokenizer.save(str(source / "tokenizer.json"))

        def fixture(codec, seed):
            return np.random.default_rng(seed).integers(0, 128, 257, dtype=np.int32), np.arange(
                31, 255, 7, dtype=np.int32
            )

        with (
            patch.object(worker, "pinned", return_value=(source, model)),
            patch.object(worker, "load_codec"),
            patch.object(worker, "fixture", side_effect=fixture),
        ):
            result = worker.benchmark(worker.implementation(str(campaign.BASELINE)), 42, 4, source)
        self.assertTrue(result["reload"])
        self.assertEqual(len(result["rows"]), 4)
        self.assertTrue(all(row["calls"] == 2 and row["moments"] for row in result["rows"]))
        self.assertFalse(list(self.root.rglob("model.safetensors")))
