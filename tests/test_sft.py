"""Offline checks. No model download or access to Zero required."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_ops, normalize_qk

from dramatist import training as sft
from dramatist.models.olmicro import model as olmicro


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

    def test_schedule(self):
        self.assertEqual(sft.lr_factor(1, 1), 1)
        self.assertEqual(sft.lr_factor(1, 100), 0.2)
        self.assertEqual(sft.lr_factor(5, 100), 1)
        self.assertLess(sft.lr_factor(100, 100), 0.001)

    def test_dropout_replay(self):
        layer = olmicro.ReplayDropout(0.5)
        x = mx.ones((128,))
        value, grad = mx.value_and_grad(
            lambda x: mx.square(olmicro.checkpoint_block(layer, x)).sum()
        )(x)
        self.assertGreater(value.item(), 0)
        self.assertEqual(grad.sum().item(), 2 * value.item())
        self.assertTrue(mx.all((grad == 0) | (grad == 8)).item())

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
