"""Regression tests for the MLX recurrence, packed loss, and compiled optimizer."""

import unittest
from dataclasses import replace

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.gated_delta import gated_delta_ops, normalize_qk

from dramatist import training as sft
from dramatist.models.olmicro import model as olmicro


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

    def test_completion_sampling(self):
        from dramatist.models.olmicro.inference import sampler

        # The penalty applies once per token type, even after two occurrences.
        sample = sampler(42, 0, 1.5)
        logits = mx.array([[2.0, 1.0, 0.0]])
        self.assertEqual([sample(logits).item() for _ in range(4)], [0, 1, 0, 0])
        self.assertEqual(sampler(42, 0, 1.5)(logits).item(), 0)
        a, b = sampler(37, 0.7, 1.5), sampler(37, 0.7, 1.5)
        draws = [a(logits).item() for _ in range(10)]
        self.assertEqual(draws, [b(logits).item() for _ in range(10)])

    def test_cached_inference(self):
        mx.random.seed(56)
        model = self.small_model()
        ids = mx.random.randint(0, 128, (2, 263))
        with self.assertRaises(ValueError):
            model(ids, cache=model.make_cache())
        model.eval()
        expected = model(ids)
        cache = model.make_cache()
        left = 0
        for right in (1, 4, 131, 255, 256, 257, 263):
            logits = model(ids[:, left:right], cache=cache)
            self.assertEqual(logits.shape, (2, 1, 128))
            self.assertTrue(mx.allclose(logits[:, 0], expected[:, right - 1], atol=1e-4).item())
            self.assertEqual(cache[1].offset, right)
            self.assertEqual(cache[0][0].shape[1], 3)
            self.assertEqual(cache[0][3].dtype, mx.float32)
            left = right

    def test_batched_decode_and_continuation(self):
        from mlx_lm.generate import BatchGenerator

        mx.random.seed(21)
        model = self.small_model()
        model.eval()
        prefix = [4, 2, 10, 24]
        shared = model.make_cache()
        model(mx.array([prefix]), cache=shared)
        gen = BatchGenerator(model, prefill_batch_size=1, completion_batch_size=2)
        self.addCleanup(gen.close)
        suffixes = [[8, 4], [6, 11, 35, 21, 8]]
        uids = gen.insert(suffixes, max_tokens=[6, 9], caches=[shared, shared])
        tokens = {uid: prefix + tail for uid, tail in zip(uids, suffixes)}
        caches = {}
        while batch := gen.next_generated():
            for r in batch:
                history = tokens[r.uid]
                expected = model(mx.array([history]))[0, -1]
                self.assertEqual(r.token, mx.argmax(expected).item())
                history.append(r.token)
                if r.finish_reason:
                    caches[r.uid] = r.prompt_cache
        self.assertEqual(len(caches), 2)
        self.assertEqual(shared[1].offset, len(prefix))
        for uid, cache in caches.items():
            more = [3, 11, 6]
            got = model(mx.array([more]), cache=cache)[0, -1]
            expected = model(mx.array([tokens[uid] + more]))[0, -1]
            self.assertTrue(mx.allclose(got, expected, atol=1e-4).item())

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

    def test_blocked_causal_attention_and_gradients(self):
        mx.random.seed(71)
        xs = [mx.random.normal((1, 2, 331, 128)) for _ in range(3)]
        dy = mx.random.normal(xs[0].shape)
        scale = 128**-0.5

        def direct(q, k, v):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")

        def blocked(q, k, v):
            return olmicro.blocked_attention(q, k, v, scale, block=128)

        out, grads = mx.vjp(blocked, xs, [dy])
        ref, expected = mx.vjp(direct, xs, [dy])
        for a, b in zip(out + grads, ref + expected, strict=True):
            self.assertTrue(mx.allclose(a, b, atol=2e-5, rtol=1e-4).item())

    def test_long_delta_matches_independent_head_gradients(self):
        mx.random.seed(72)
        shape = (1, 8193, 3, 32)
        xs = [mx.random.normal(shape) * 0.05 for _ in range(3)]
        xs.extend([mx.full(shape[:3], -0.05), mx.full(shape[:3], 0.5)])
        dy = mx.random.normal(shape)
        _, grads = mx.vjp(olmicro.chunk_delta, xs, [dy])
        for i in range(3):
            head = [x[:, :, i : i + 1] for x in xs]
            _, expected = mx.vjp(olmicro.chunk_delta, head, [dy[:, :, i : i + 1]])
            for a, b in zip(grads, expected, strict=True):
                self.assertTrue(mx.allclose(a[:, :, i : i + 1], b, atol=1e-5).item())

    def test_window_loss_respects_sparse_next_token_positions(self):
        from dramatist.training.loss import window_loss

        model = self.small_model()
        ids = np.arange(128, dtype=np.int32)
        pos = np.array([49, 50, 88, 126], dtype=np.int32)
        logits = model(mx.array(ids)[None])[0, mx.array(pos)]
        expected = nn.losses.cross_entropy(logits, mx.array(ids[pos + 1]), reduction="sum")
        self.assertAlmostEqual(window_loss(model, [(ids, pos)]).item(), expected.item(), places=4)

    def test_window_checkpoints_match_standard_backbone(self):
        mx.random.seed(73)
        args = replace(self.small_model().args, linear_num_key_heads=4, linear_num_value_heads=4)
        model = olmicro.Model(args)
        model.train()
        ids = mx.random.randint(0, args.vocab_size, (1, 259))
        dy = mx.random.normal((1, 259, args.hidden_size))

        def compare(window):
            def objective(backbone):
                return (backbone(ids, window=window) * dy).sum()

            loss, grads = nn.value_and_grad(model.model, objective)(model.model)
            return loss.item(), dict(tree_flatten(grads))

        for dtype, tolerance in ((mx.float32, 1e-4), (mx.bfloat16, 0.02)):
            model.set_dtype(dtype)
            ref, expected = compare(False)
            loss, grads = compare(True)
            self.assertAlmostEqual(loss, ref, delta=1e-3)
            self.assertEqual(grads.keys(), expected.keys())
            for name, grad in grads.items():
                a = grad.astype(mx.float32)
                b = expected[name].astype(mx.float32)
                relative = mx.linalg.norm(a - b) / mx.maximum(mx.linalg.norm(b), 1e-6)
                self.assertLess(relative.item(), tolerance, (dtype, name))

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
        master = {"proj": {"weight": mx.ones((16, 4))}, "weight": mx.ones((128, 16))}
        update, state = sft.make_update(master)
        reference = master
        opt = optim.AdamW(0.0, weight_decay=0.0, bias_correction=True)
        for step in range(1, 5):
            grads = tree_map(lambda p: mx.random.normal(p.shape), master)
            rate = 1e-4 / step
            opt.learning_rate = rate
            reference = opt.apply_gradients(tree_map(lambda g, n=step + 3: g / n, grads), reference)
            master, weights = update(master, grads, mx.array(step + 3), mx.array(rate))
            mx.eval(master, weights, state)
            for name, actual in tree_flatten(master):
                expected = dict(tree_flatten(reference))[name]
                self.assertTrue(mx.allclose(actual, expected, atol=1e-7, rtol=1e-7).item())
                self.assertTrue(
                    mx.array_equal(
                        dict(tree_flatten(weights))[name], expected.astype(mx.bfloat16)
                    ).item()
                )
            self.assertEqual(state["step"].item(), step)


if __name__ == "__main__":
    unittest.main()
