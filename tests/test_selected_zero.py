import unittest
from pathlib import Path
from unittest.mock import patch

from dramatist.chat.selected import catalog, generate_updates
from dramatist.chat.zero import EXPORTS
from experiments.zero import config


class SelectedZeroTests(unittest.TestCase):
    def test_pairing(self):
        models = catalog()
        self.assertFalse(models.keys() & EXPORTS.keys())
        self.assertEqual(len({s.sha256 for s in models.values()}), 6)
        self.assertEqual(
            [s.size for s in models.values() if s.stage == "rl"], ["275m", "450m", "810m"]
        )
        for size, parent in config("rl/zero-rl-selection")["models"].items():
            sft = models[f"zero-{size}-sft-e3"]
            self.assertEqual((sft.path, sft.sha256), (parent["path"], parent["model_sha256"]))
            name = f"zero-{size}-rl-190"
            rl = models[name]
            self.assertEqual(rl.path, f"runs/zero-e3-380/{size}/variant-b/rl/step-190")
            self.assertNotIn("path", rl.describe(name))
            self.assertIn("Step 190", rl.describe(name)["label"])

    @patch("dramatist.chat.zero.verify")
    @patch("dramatist.chat.comparison.Checkpoint")
    def test_verify_before_load_and_reuse(self, load, verify):
        root = Path("/outputs")
        models = {}
        name = "zero-450m-rl-190"
        spec = catalog()[name]
        payload = {
            "models": [name],
            "turns": [],
            "prompt": "Hi",
            "max_tokens": 8,
            "temperature": 0.7,
            "presence_penalty": 1.5,
        }
        load.return_value.reply.side_effect = lambda *_: iter([{"text": "Hello", "finish": "stop"}])
        with self.assertRaises(ValueError):
            list(generate_updates(dict(payload, models=["../invalid"]), root, models))
        verify.assert_not_called()
        verify.side_effect = ValueError("wrong digest")
        with self.assertRaisesRegex(ValueError, "wrong digest"):
            list(generate_updates(payload, root, models))
        load.assert_not_called()
        verify.side_effect = None
        for _ in range(2):
            response = list(generate_updates(payload, root, models))
            self.assertEqual(response[0][name]["text"], "Hello")
        verify.assert_any_call(root / spec.path / "model.safetensors", spec.sha256)
        load.assert_called_once_with(root / spec.path)
