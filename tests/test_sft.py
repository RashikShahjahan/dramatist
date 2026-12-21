"""Offline checks. No model download or access to Zero required."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.gated_delta import gated_delta_ops, normalize_qk
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models

from dramatist import training as sft
from dramatist.cli.train import main
from dramatist.models.olmicro import model as olmicro
from dramatist.training.checkpoint import export
from tests import test_fast_paths


class Tokenizer:
    """One ID per character, plus distinct ChatML tokens."""

    def token_to_id(self, token):
        return {"<|im_start|>": 1, "<|im_end|>": 2}[token]

    def encode(self, text, add_special_tokens=False):
        text = text.replace("<|im_start|>", "\x01")
        return SimpleNamespace(ids=list(map(ord, text)))


class TestSFT(unittest.TestCase):
    def test_all_turns_once(self):
        messages = [
            {"role": "user", "content": "u" * 90},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "x" * 150},
        ]
        windows = sft.encode(messages, Tokenizer(), 64)
        targets = [int(t) for ids, pos in windows for t in ids[pos + 1]]
        self.assertEqual(targets, [*map(ord, "hello"), 2, *([ord("x")] * 150), 2])
        self.assertTrue(all(len(ids) <= 64 for ids, _ in windows))
        with self.assertRaises(ValueError):
            sft.encode(messages[1:], Tokenizer(), 64)

    def test_grouped_query_attention(self):
        args = replace(test_fast_paths.TestMetal.small_model().args, num_attention_heads=2)
        grouped = olmicro.Attention(args)
        expanded = olmicro.Attention(replace(args, num_key_value_heads=2))
        expanded.update(grouped.parameters())
        expanded.k_proj.weight = mx.tile(grouped.k_proj.weight, (2, 1))
        expanded.v_proj.weight = mx.tile(grouped.v_proj.weight, (2, 1))
        x = mx.random.normal((1, 65, args.hidden_size))
        self.assertTrue(mx.allclose(grouped(x), expanded(x), atol=1e-5).item())

    def test_schedule(self):
        self.assertEqual(sft.lr_factor(1, 1), 1)
        self.assertEqual(sft.lr_factor(1, 100), 0.2)
        self.assertEqual(sft.lr_factor(5, 100), 1)
        self.assertLess(sft.lr_factor(100, 100), 0.001)

    def test_full_sft_checkpoint(self):
        mx.random.seed(17)
        model = test_fast_paths.TestMetal.small_model()
        model.freeze()
        model.eval()
        sft.prepare_model(model)
        before = dict(tree_flatten(model.parameters()))
        self.assertTrue(model.training)
        self.assertEqual(before.keys(), dict(tree_flatten(model.trainable_parameters())).keys())
        self.assertTrue(all(p.dtype == mx.bfloat16 for p in before.values()))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps(asdict(model.args)))
            (root / "tokenizer_config.json").write_text("{}")
            vocab = {"?": 0, "<|im_start|>": 1, "<|im_end|>": 2, "Hi": 3}
            tok = HFTokenizer(models.WordLevel(vocab, unk_token="?"))
            tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
            tok.save(str(root / "tokenizer.json"))
            export(model, root, root / "base", {})
            row = {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                ]
            }
            (root / "train.jsonl").write_text((json.dumps(row) + "\n") * 3)
            argv = [
                "train",
                "--model",
                str(root / "base"),
                "--data",
                str(root / "train.jsonl"),
                "--output",
                str(root / "out"),
                "--epochs",
                "1",
                "--no-pack",
                "--batch-size",
                "2",
                "--val-size",
                "1",
                "--learning-rate",
                "0.001",
            ]
            with patch("sys.argv", argv), patch("wandb.init") as init:
                main()
            run = init.return_value.__enter__.return_value
            run.log.assert_called_once()
            metrics = run.log.call_args.args[0]
            self.assertEqual(metrics["step"], 1)
            self.assertGreater(metrics["train/loss"], 0)
            dest = root / "out/epoch-1"
            metadata = json.loads((dest / "training.json").read_text())
            self.assertEqual(metadata["method"], "full_sft")
            self.assertEqual(metadata["learning_rate"], 0.001)
            self.assertEqual(metadata["trainable_parameters"], sum(p.size for p in before.values()))
            self.assertEqual(metadata["step"], 1)
            self.assertGreater(metadata["validation_loss"], 0)
            self.assertEqual(metrics["validation/loss"], metadata["validation_loss"])
            after = dict(tree_flatten(olmicro.load(dest).parameters()))
            self.assertEqual(before.keys(), after.keys())
            for key in (
                "model.embed_tokens.weight",
                "lm_head.weight",
                "model.layers.0.mlp.up_proj.weight",
                "model.layers.0.linear_attn.q_conv1d.weight",
                "model.layers.1.self_attn.attn_gate.weight",
            ):
                self.assertFalse(mx.array_equal(before[key], after[key]).item(), key)

    def test_delta_forward_and_backward(self):
        mx.random.seed(123)
        shape = (1, 73, 2, 8)
        q, k = normalize_qk(
            mx.random.normal(shape), mx.random.normal(shape), inv_scale=8**-0.5, eps=1e-6
        )
        v = mx.random.normal((1, 73, 2, 16))
        g = -mx.random.uniform(shape=shape[:3]) * 0.1
        beta = mx.random.uniform(shape=shape[:3]) * 2

        def reference(q, k, v, g, beta):
            return gated_delta_ops(q, k, v, mx.exp(g), beta)[0]

        def compare(inputs):
            expected = reference(*inputs)
            actual = olmicro.chunk_delta(*inputs)
            self.assertTrue(mx.allclose(expected, actual, atol=3e-5).item())

            def grads(fn):
                return mx.grad(lambda *xs: mx.sum(fn(*xs)), argnums=list(range(5)))(*inputs)

            for a, b in zip(grads(reference), grads(olmicro.chunk_delta)):
                self.assertTrue(mx.allclose(a, b, atol=5e-4, rtol=1e-4).item())

        compare((q, k, v, g, beta))
        compare((q, mx.repeat(k[:, :1], 73, axis=1), v, g * 0, mx.full(beta.shape, 1.9)))


if __name__ == "__main__":
    unittest.main()
