"""Regression tests for the MLX recurrence, packed loss, and compiled optimizer."""

import unittest

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.gated_delta import gated_delta_ops, normalize_qk

import olmicro
import sft


@unittest.skipUnless(mx.metal.is_available(), "Requires Metal")
class TestMetal(unittest.TestCase):
    def assert_same_vjp(self, fast, reference, *xs):
        dy = mx.random.normal(xs[0].shape, dtype=mx.bfloat16)
        actual, grads = mx.vjp(fast, list(xs), [dy])
        expected, ref = mx.vjp(reference, list(xs), [dy])
        for i, (a, b) in enumerate(zip(actual + grads, expected + ref, strict=True)):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(mx.array_equal(a, b).item(), f"Output or gradient {i}")

    def test_dropout_shapes_and_keys(self):
        layer = olmicro.ReplayDropout(0.05)
        for seed, length in [(47, 128), (97, 65), (77, 128)]:
            key = mx.random.key(seed)
            layer._key = key
            x = mx.random.normal((2, length, 640), dtype=mx.bfloat16)
            mask = mx.random.bernoulli(0.95, x.shape, key=key)
            self.assert_same_vjp(layer, lambda x, mask=mask: (x * mask) * (1 / 0.95), x)

    def test_delta_and_all_gradients(self):
        # Random cotangents catch transposed time/head axes missed by sum().
        mx.random.seed(13)
        for n, dtype, repeated in [
            (1, mx.float32, False),
            (64, mx.float32, False),
            (129, mx.float32, False),
            (73, mx.float32, True),
            (130, mx.bfloat16, False),
            (257, mx.float32, False),
            (259, mx.bfloat16, False),
        ]:
            with self.subTest(n=n, dtype=dtype):
                batch = 1 if n > 256 else 2
                heads, width = (8, 256) if n >= 130 else (2, 32)
                shape = (batch, n, heads, 128)
                q, k = normalize_qk(
                    mx.random.normal(shape), mx.random.normal(shape), inv_scale=128**-0.5, eps=1e-6
                )
                v = mx.random.normal((batch, n, heads, width))
                g = -mx.random.uniform(shape=shape[:3]) * 0.05
                beta = mx.random.uniform(shape=shape[:3]) * 2
                if repeated:
                    k = mx.repeat(k[:, :1], n, axis=1)
                    g, beta = mx.zeros_like(g), mx.full(beta.shape, 1.9)
                elif n > 64:
                    g[:, 63] = -100  # Strong decay and a zero update
                    beta[:, 64] = 0
                xs = [x.astype(dtype) for x in (q, k, v, g, beta)]
                xs[3] = g
                dy = mx.random.normal(v.shape).astype(dtype)

                def reference(q, k, v, g, beta, dtype=dtype):
                    return gated_delta_ops(q, k, v, mx.exp(g), beta)[0].astype(dtype)

                # The recurrence accumulates in FP32 even with rounded BF16 inputs.
                ref, grads = mx.vjp(reference, [x.astype(mx.float32) for x in xs], [dy])
                out, actual = mx.vjp(olmicro.chunk_delta, xs, [dy])
                for a, b in zip(out + actual, ref + grads, strict=True):
                    a = a.astype(mx.float32)
                    b = b.astype(mx.float32)
                    rel = mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(b), 1e-6)
                    self.assertLess(rel.item(), 0.005 if dtype == mx.bfloat16 else 5e-5)

    @staticmethod
    def small_model():
        model = olmicro.Model(
            olmicro.ModelArgs(
                model_type="olmicro",
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=1,
                num_key_value_heads=1,
                rms_norm_eps=1e-6,
                vocab_size=128,
                max_position_embeddings=4096,
                linear_num_key_heads=1,
                linear_num_value_heads=1,
                linear_key_head_dim=128,
                linear_value_head_dim=32,
                linear_conv_kernel_dim=4,
                linear_allow_neg_eigval=True,
                tie_word_embeddings=False,
                attention_bias=False,
                rope_theta=None,
                head_dim=64,
                layer_types=["linear_attention", "full_attention"],
            )
        )
        model.train()
        return model

    def test_chunked_head(self):
        # Just over the cutoff, so there is also a one-token final chunk.
        mx.random.seed(37)
        model = self.small_model()
        model.set_dtype(mx.bfloat16)
        ids = np.random.default_rng(37).integers(0, 128, 2050, dtype=np.int32)
        pack = [(ids, np.arange(2049, dtype=np.int32))]

        def direct(model):
            logits = model(mx.array(ids[:-1])[None])[0].astype(mx.float32)
            return nn.losses.cross_entropy(logits, mx.array(ids[1:]), reduction="sum")

        loss, grads = nn.value_and_grad(model, sft.pack_loss)(model, pack)
        expected, ref = nn.value_and_grad(model, direct)(model)
        self.assertAlmostEqual(loss.item(), expected.item(), delta=0.01)
        for name, grad in tree_flatten(grads):
            a = grad.astype(mx.float32)
            b = dict(tree_flatten(ref))[name].astype(mx.float32)
            self.assertLess(
                mx.linalg.norm(a - b).item(), 0.01 * mx.linalg.norm(b).item() + 1e-6, name
            )

    def test_batched_windows(self):
        # Small model, real Olmicro head width. Unequal right padding, more
        # than one group, and windows out of order exercise label alignment.
        mx.random.seed(23)
        model = self.small_model()
        rng = np.random.default_rng(23)
        pack = [
            (rng.integers(0, 128, n, dtype=np.int32), np.arange(0, n - 1, 3, dtype=np.int32))
            for n in (78, 124, 74)
        ]

        def separate(model):
            loss = 0
            for ids, pos in pack:
                logits = model(mx.array(ids[:-1])[None])[0, mx.array(pos)]
                loss = loss + nn.losses.cross_entropy(
                    logits, mx.array(ids[pos + 1]), reduction="sum"
                )
            return loss

        loss, grads = nn.value_and_grad(model, sft.pack_loss)(model, pack)
        expected, ref = nn.value_and_grad(model, separate)(model)
        self.assertAlmostEqual(loss.item(), expected.item(), delta=1e-4)
        for (name, a), (_, b) in zip(tree_flatten(grads), tree_flatten(ref), strict=True):
            self.assertTrue(mx.allclose(a, b, atol=5e-5, rtol=1e-4).item(), name)


class TestUpdate(unittest.TestCase):
    def test_compiled_adamw(self):
        mx.random.seed(7)
        master = {"proj": {"lora_a": mx.ones((16, 4))}, "weight": mx.ones((128, 16))}
        update, state = sft.make_update(master)
        reference = master
        adapter, dense = [
            optim.AdamW(0.0, weight_decay=0.0, bias_correction=True) for _ in range(2)
        ]
        opt = optim.MultiOptimizer([adapter, dense], [lambda name, _: name.endswith("lora_a")])
        for step in range(1, 5):
            grads = tree_map(lambda p: mx.random.normal(p.shape), master)
            rate = 1e-4 / step
            adapter.learning_rate = rate
            dense.learning_rate = rate / 2
            reference = opt.apply_gradients(tree_map(lambda g, n=step + 3: g / n, grads), reference)
            master, weights = update(
                master, grads, mx.array(step + 3), mx.array(rate), mx.array(rate / 2)
            )
            mx.eval(master, weights, state)
            for name, actual in tree_flatten(master):
                expected = dict(tree_flatten(reference))[name]
                self.assertTrue(mx.allclose(actual, expected, atol=1e-7, rtol=1e-7).item())
                self.assertTrue(
                    mx.array_equal(
                        dict(tree_flatten(weights))[name], expected.astype(mx.bfloat16)
                    ).item()
                )
            self.assertEqual([s["step"].item() for s in state["states"]], [step, step])


if __name__ == "__main__":
    unittest.main()
