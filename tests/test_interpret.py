"""Offline checks for the matched §7 extraction, steering and reporting pipeline."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer, models

from dramatist.common.profiles import CHARACTER, read_json
from dramatist.interpretability import inference, run
from dramatist.interpretability.analysis import analyze, compare, weight_comparison
from dramatist.interpretability.judge import parse_scores, score
from dramatist.interpretability.steering import interventions, steer
from tests import test_fast_paths


class TestAnalysis(unittest.TestCase):
    def test_paired_deltas(self):
        base = np.arange(1, 49).reshape(8, 2, 3)
        x, y = np.eye(3)[:2]
        states = {"base": base, "prompt": base + x, "sft": base + y, "rl": base + 2 * y}
        summary, deltas = compare(states, 5, 200)
        self.assertEqual(summary, compare(states, 5, 200)[0])
        self.assertEqual(summary["direction_cosines"]["prompt vs sft"], [0, 0])
        self.assertEqual(summary["direction_cosines"]["sft vs rl"], [1, 1])
        np.testing.assert_array_equal(deltas["prompt"], [x, x])
        prompt = summary["conditions"]["prompt"]
        self.assertEqual(prompt["split_half_cosine"]["low"], [1, 1])
        np.testing.assert_allclose(
            prompt["normalized_l2"], 1 / np.linalg.norm(base.mean(0), axis=1)
        )
        self.assertTrue(min(summary["noise"]["base"]["high"]) > 0)
        with self.assertRaises(ValueError):
            compare({"base": base, "prompt": base[:2]}, 1, 1)

    def test_windows_and_random_norms(self):
        x = np.arange(1, 81, dtype=np.float32).reshape(10, 8)
        self.assertEqual(len(list(interventions({"prompt": x}, 1))), 3)
        cases = dict(interventions({"prompt": x, "sft": 2 * x, "rl": 5 * x}, 1))
        self.assertEqual(len(cases), 6)
        extended = dict(interventions({"prompt": x, "sft": 2 * x, "rl": 5 * x}, 1, include_rl=True))
        self.assertEqual(set(extended) - set(cases), {"rl-0.125", "rl-0.25"})
        np.testing.assert_allclose(extended["rl-0.25"][3], x[3] * 1.25)
        self.assertEqual(cases["baseline"], {})
        self.assertEqual(list(cases["prompt-0.125"]), [3, 4, 5, 6])
        np.testing.assert_allclose(cases["sft-0.25"][3], x[3] * 0.5)
        self.assertEqual(list(cases["random-0.25"]), list(range(9)))
        for i, v in cases["random-0.25"].items():
            np.testing.assert_allclose(np.linalg.norm(v), np.linalg.norm(x[i]) * 0.5, rtol=1e-6)
            self.assertFalse(np.array_equal(v, x[i] * 0.5))

    def test_custom_judge_gets_no_condition_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"question": "Q", "response": "A", "condition": "rl-0.25", "index": 3}]
            judge = AsyncMock()
            judge.complete.return_value = {"character": 1, "coherence": 2}
            with patch("dramatist.interpretability.judge.Endpoint") as http:
                asyncio.run(score(Path(tmp), rows, "persona", "test", "offline", endpoint=judge))
                http.assert_not_called()
            self.assertEqual(
                json.loads(judge.complete.call_args.args[0][1]["content"]),
                {"question": "Q", "response": "A"},
            )
            saved = run.read_rows(Path(tmp) / "judgments.jsonl")
            self.assertEqual((saved[0]["condition"], saved[0]["character"]), ("rl-0.25", 1))

    def test_blind_judge_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"question": "Q", "response": "R", "condition": "prompt-0.125", "index": 0}]
            with patch("dramatist.interpretability.judge.Endpoint") as endpoint:
                call = endpoint.return_value.complete = AsyncMock(
                    return_value={"character": 2, "coherence": 1}
                )
                for _ in range(2):
                    asyncio.run(score(Path(tmp), rows, "persona", "test", "offline"))
                call.assert_awaited_once()
                self.assertEqual(
                    json.loads(call.call_args.args[0][1]["content"]),
                    {"question": "Q", "response": "R"},
                )
                with self.assertRaises(ValueError):
                    asyncio.run(score(Path(tmp), rows, "changed", "test", "offline"))
        for bad in (
            "{}",
            "false",
            '{"character":true,"coherence":3}',
            '{"character":2,"coherence":4}',
        ):
            with self.assertRaises(ValueError):
                parse_scores(bad)


class TestInterpretMetal(unittest.TestCase):
    def test_exact_span_and_cached_injection(self):
        mx.random.seed(32)
        model = test_fast_paths.TestMetal.small_model()
        model.eval()
        ids = mx.array([[2, 4, 6, 8, 10]])
        core = model.model
        h = core.embed_norm(core.embed_tokens(ids) * core.embed_scale)
        first = model.layers[0](h)
        last = model.layers[1](first)
        expected = mx.stack([x[0, 3:].mean(0) for x in (first, last)])
        actual = inference.measure(model, [2, 4, 6], [8, 10])
        np.testing.assert_allclose(actual, np.asarray(expected), atol=1e-6)
        delta = mx.random.normal((64,))
        logits = model.lm_head(core.norm(model.layers[1](first + delta)))
        cache = model.make_cache()
        with inference.steering(model, {0: delta}):
            for left, right in ((0, 3), (3, 4), (4, 5)):
                got = model(ids[:, left:right], cache)
                self.assertTrue(mx.allclose(got, logits[:, right - 1 : right], atol=1e-4).item())
        self.assertTrue(mx.allclose(model(ids), model.lm_head(core.norm(last))).item())

    def test_partial_then_full_run(self):
        # Synthetic weights and token responses only. Exercise the real statistics,
        # weight checks, stage transitions, cache and HTML without network calls.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            paths = [Path(tmp).resolve() / n for n in ("base", "sft", "rl")]
            for i, path in enumerate(paths):
                path.mkdir()
                (path / "config.json").write_text("{}")
                Tokenizer(models.WordLevel({"<|im_end|>": 0, "?": 1}, unk_token="?")).save(
                    str(path / "tokenizer.json")
                )
                w = mx.array([[1.0, 0.0], [0.0, 1.0 - 2 * i]])
                mx.save_safetensors(
                    str(path / "model.safetensors"),
                    {"model.embed_tokens.weight": w, "lm_head.weight": w},
                )
            stats = weight_comparison(*paths[:2])
            self.assertEqual(stats["lm_head.weight"]["below_099"], 1)
            seen = []

            def generate(model, tokenizer, questions, seed, **kwargs):
                seen.append(len(questions))
                return [{"question": q, "ids": [17, 19], "response": "<unsafe>"} for q in questions]

            model = test_fast_paths.TestMetal.small_model()

            def measure(m, prefix, response):
                self.assertEqual(response, [17, 19])
                return np.full((2, 64), len(prefix) + paths.index(m), dtype=np.float32)

            with (
                patch.object(inference, "generate", generate),
                patch.object(inference, "open_model", return_value=model),
            ):
                run.prepare(root, CHARACTER, paths[0], 42)
                plan = run.plan_for(root, CHARACTER)
                with (
                    patch.object(inference, "measure", measure),
                    patch.object(inference, "open_model", side_effect=lambda p: p),
                ):
                    run.extract(root, plan, None, None)
                    analyze(root, plan)
                    steer(root, plan, None, "")
                    self.assertEqual(seen, [200, 100, 100, 100, 20])
                    run.extract(root, plan, *paths[1:])
                    with self.assertRaisesRegex(ValueError, "analyze"):
                        steer(root, plan, None, "")
                    analyze(root, run.plan_for(root, CHARACTER))
                    steer(root, plan, None, "")
                    steer(root, plan, None, "")
                    self.assertEqual(seen, [200, 100, 100, 100, 20, 100, 100, 100])
            self.assertEqual(len(run.read_rows(root / "steering/responses.jsonl")), 620)
            self.assertEqual(len(read_json(root / "analysis/summary.json")["direction_cosines"]), 3)
            self.assertIn("&lt;unsafe&gt;", (root / "report.html").read_text())
            (root / "reference-responses.jsonl").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Input changed"):
                run.plan_for(root, CHARACTER)
