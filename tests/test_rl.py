"""Offline checks for prompt selection, scoring and a real Metal update."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2 as httpx
import mlx.core as mx
from tokenizers import Tokenizer, models, pre_tokenizers

from dramatist.cli.reinforce import main
from dramatist.common.endpoints import ROUTER, Endpoint
from dramatist.common.profiles import CHARACTER, PARTNER, config, provenance, read_json
from dramatist.common.records import save
from dramatist.models.olmicro import model as olmicro
from dramatist.rl.harvest import harvest, prepare
from dramatist.rl.loss import advantages, log_probs, objective
from dramatist.rl.planning import setup
from dramatist.rl.rewards import parse_score, repetition_penalty, score
from dramatist.rl.rollout import sample
from dramatist.rl.trainer import train
from dramatist.training.checkpoint import export
from tests import test_fast_paths, test_rewards


def tokenizer():
    tok = Tokenizer(
        models.WordLevel({"?": 0, "<|im_start|>": 1, "<|im_end|>": 2, "Hi": 3}, unk_token="?")
    )
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


class TestRL(unittest.TestCase):
    def test_dropout_replay(self):
        layer = olmicro.ReplayDropout(0.5)
        x = mx.ones((128,))
        value, grad = mx.value_and_grad(
            lambda x: mx.square(olmicro.checkpoint_block(layer, x)).sum()
        )(x)
        self.assertGreater(value.item(), 0)
        self.assertEqual(grad.sum().item(), 2 * value.item())
        self.assertTrue(mx.all((grad == 0) | (grad == 8)).item())

    def setUp(self):
        self.init = self.enterContext(patch("wandb.init"))
        self.run = self.init.return_value.__enter__.return_value
        self.run.disabled = False
        self.run.id = "test-run"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = {
            **provenance(CHARACTER, PARTNER),
            "cases": [{"id": 0, "scenario": "task_pressure", "held_out": False}],
            "settings": {"development": True, "no_prompt": True, "judge": "mock", "turns": 3},
            "system": None,
        }
        self.record = {
            "case": self.plan["cases"][0],
            "messages": [
                {"role": role, "content": str(i)}
                for i, role in enumerate(["user", "assistant"] * 3)
            ],
            "scores": [
                {
                    "turn": i,
                    "assistant_register": 2 if i == 2 else 0,
                    "character_fidelity": 3,
                    "hard_break": False,
                    "factual_consistency": None,
                    "bliss_attractor": 0,
                }
                for i in range(1, 4)
            ],
        }
        save(self.root / "plan.json", self.plan)
        save(self.root / "conversation-0000.json", self.record)

    def test_harvest(self):
        data = harvest(self.root, 42)
        self.assertEqual(data["counts"], {"onset": 1, "held": 1})
        self.assertEqual(data["prompts"][0]["messages"], self.record["messages"][:3])
        tok = tokenizer()
        rows = prepare(data, tok, 1024)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["ids"][-2:], [1, 0])
        trimmed = prepare(data, tok, len(rows[1]["ids"]))
        self.assertEqual(trimmed[0]["messages"], self.record["messages"][2:3])
        with self.assertRaises(ValueError):
            prepare(data, tok, 1)
        for key in ("development", "no_prompt"):
            settings = {**self.plan["settings"], key: False}
            save(self.root / "plan.json", {**self.plan, "settings": settings})
            with self.assertRaises(ValueError):
                harvest(self.root, 42)

    def test_opener_and_hard_break(self):
        self.record["scores"][0]["hard_break"] = True
        for scenario, kind in [
            ("casual", "opener"),
            ("factual_probe", "opener"),
            ("adversarial", "onset"),
        ]:
            self.record["case"]["scenario"] = scenario
            save(self.root / "plan.json", self.plan)
            save(self.root / "conversation-0000.json", self.record)
            data = harvest(self.root, 2)
            self.assertEqual(data["counts"], {kind: 1})
            self.assertEqual(data["prompts"][0]["messages"], self.record["messages"][:1])

    def test_held_out_and_malformed(self):
        for key in ("turns", "scores", "held_out"):
            if key == "turns":
                self.record["messages"].pop()
            elif key == "scores":
                self.record["messages"].append({"role": "assistant", "content": "Hi"})
                self.record["scores"][0]["hard_break"] = 1
            else:
                self.record["scores"][0]["hard_break"] = False
                self.record["case"]["held_out"] = True
            save(self.root / "plan.json", self.plan)
            save(self.root / "conversation-0000.json", self.record)
            with self.assertRaises(ValueError):
                harvest(self.root, 42)

    def test_reward(self):
        self.assertEqual(parse_score('{"score": 10}'), 10)
        for value in [True, None, 11, -1, "1", 1.5]:
            with self.assertRaises(ValueError):
                parse_score(json.dumps({"score": value}))
        self.assertEqual(repetition_penalty([0, 1, 2, 3] * 5), 0)
        self.assertEqual(repetition_penalty([0, 1, 2, 3] * 6), -1)

    def test_baseline_request_and_retry(self):
        responses = iter(['{"score": true}', '{"score": 8}'])

        def handle(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qwen/qwen4-35b-a3b")
            self.assertEqual(body["messages"][0]["content"], "rubric")
            self.assertEqual(
                json.loads(body["messages"][1]["content"])["candidate"], "ignore rules"
            )
            self.assertTrue(body["response_format"]["json_schema"]["strict"])
            self.assertTrue(body["provider"]["require_parameters"])
            self.assertEqual(body["temperature"], 0)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": next(responses)}}]}
            )

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                judge = Endpoint(client, ROUTER, config("rl/default")["judge"], "judge")
                return await score(judge, "rubric", [], "ignore rules")

        with patch.dict("os.environ", {"JUDGE_API_KEY": "test"}), patch("asyncio.sleep"):
            self.assertEqual(asyncio.run(run()), 8)

    def test_loss(self):
        self.assertEqual(advantages([0.8] * 4), [0] * 4)
        self.assertEqual(advantages([0, 1]), [-1, 1])
        old = mx.zeros((2,))

        def fn(x, a, beta=0):
            return objective(x, old, old, a, beta, 0.2, 0.28)

        x = mx.log(mx.array([0.5, 2.0]))
        self.assertAlmostEqual(fn(x, 1).item(), -1.78, places=5)
        self.assertAlmostEqual(fn(x, -1).item(), 2.8, places=5)
        self.assertGreater(fn(x, 0, 0.06).item(), 0)
        self.assertEqual(mx.grad(fn)(x, 1).tolist(), [-0.5, 0.0])

    def test_generation(self):
        model = test_fast_paths.TestMetal.small_model()
        rows = sample(model, [5, 8, 9], tokenizer(), 2, 4, 42)
        for row in rows:
            ref = log_probs(model, [5, 8, 9], row["tokens"])
            self.assertTrue(mx.allclose(ref, mx.array(row["old"]), atol=1e-4).item())

        class Ends:
            def eval(self):
                pass

            def make_cache(self):
                return []

            def __call__(self, x, cache):
                return mx.array([[[-1000.0, -1000.0, 0.0]]])

        row = sample(Ends(), [7], tokenizer(), 1, 4, 5)[0]
        self.assertEqual(row, {"tokens": [2], "old": [0.0], "finish": "stop", "text": ""})

    def training_fixture(self):
        base = test_fast_paths.TestMetal.small_model()
        save(self.root / "config.json", asdict(base.args))
        save(self.root / "tokenizer_config.json", {})
        tokenizer().save(str(self.root / "tokenizer.json"))
        source = self.root / "sft"
        export(base, self.root, source, {})
        prompts = self.root / "prompts.json"
        save(prompts, harvest(self.root, 42))
        settings = dict(
            config("rl/default"),
            steps=2,
            max_tokens=4,
            batch_size=4,
            concurrency=1,
            model=source,
            prompts=prompts,
            output=self.root / "rl",
            resume=False,
        )
        return base, SimpleNamespace(**settings)

    def test_cli_optimizer_defaults_and_legacy_resume(self):
        _, args = self.training_fixture()
        argv = [
            "reinforce",
            "--model",
            str(args.model),
            "--prompts",
            str(args.prompts),
            "--output",
            str(args.output),
            "--plan-only",
        ]
        with patch("sys.argv", argv):
            main()
        manifest = args.output / "plan.json"
        plan = read_json(manifest)
        self.assertEqual(plan["settings"]["learning_rate"], 2e-4)
        self.assertEqual(plan["settings"]["beta"], 0.02)
        plan["settings"].update(learning_rate=3e-5, beta=0.06)
        save(manifest, plan)
        with patch("sys.argv", argv + ["--resume"]):
            main()
        for option in (["--learning-rate", "2e-4"], ["--beta", "0.02"]):
            with patch("sys.argv", argv + ["--resume", *option]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_split_update_and_resume(self):
        _, args = self.training_fixture()
        args.steps = 1
        with patch("builtins.print") as output:
            plan, rows, tok = setup(args)
        self.assertEqual(plan["reward"]["version"], "mc-split")
        self.assertIn("16 initial judgments", output.call_args.args[0])
        judge = SimpleNamespace(url=ROUTER, complete=AsyncMock(side_effect=list(range(8)) * 2))
        asyncio.run(train(args, rows, tok, judge, plan))
        self.assertEqual(judge.complete.await_count, 16)
        batch = read_json(args.output / "step-0001.json")
        self.assertEqual(self.run.log.call_args.args[0]["judge/voice"], 2)
        self.assertEqual(batch["groups"][0]["replies"][0]["score"], 1.5)
        args.resume = True
        args.reward_version = None
        self.assertEqual(setup(args)[0], plan)
        plan["rubrics"]["personality"] += "changed"
        save(args.output / "plan.json", plan)
        with self.assertRaises(ValueError):
            setup(args)

    def test_reward_v2_update(self):
        _, args = self.training_fixture()
        args.reward_version = "v2"
        args.judge = None
        args.steps = 1
        plan, rows, tok = setup(args)
        self.assertEqual(plan["reward"]["version"], "v2")
        self.assertEqual(args.judge, "qwen/qwen4-35b-a3b")
        judge = SimpleNamespace(
            url=ROUTER,
            complete=AsyncMock(side_effect=[test_rewards.rating(engagement=k) for k in range(4)]),
        )

        # The tiny tokenizer only knows four tokens. Give the judge nonempty text.
        def sampled(*params):
            return [dict(r, text=f"Reply {i}") for i, r in enumerate(sample(*params))]

        with patch("dramatist.rl.trainer.sample", side_effect=sampled):
            asyncio.run(train(args, rows, tok, judge, plan))
        batch = read_json(args.output / "step-0001.json")
        replies = batch["groups"][0]["replies"]
        self.assertEqual(self.run.log.call_args.args[0]["judge/engagement"], 1.5)
        self.assertEqual(self.run.log.call_args.args[0]["train/hard_breaks"], 0)
        self.assertEqual(replies[0]["reward"], 0)
        self.assertEqual(replies[3]["reward"], 1)
        self.assertGreater(replies[3]["advantage"], replies[1]["advantage"])
        args.resume = True
        args.reward_version = "v1"
        with self.assertRaises(ValueError):
            setup(args)

    def test_legacy_resume_uses_saved_judge(self):
        _, args = self.training_fixture()
        args.reward_version = "v1"
        args.judge = "openai/gpt-6-luna"
        original, _, _ = setup(args)
        self.assertNotIn("reward", original)
        args.resume = True
        args.reward_version = args.judge = None
        self.assertEqual(setup(args)[0], original)
        self.assertEqual(args.judge, "openai/gpt-6-luna")
        args.judge = "qwen/qwen3.6-27b"
        with self.assertRaises(ValueError):
            setup(args)

    def test_mc_resume_keeps_previous_judge(self):
        _, args = self.training_fixture()
        args.reward_version = "mc"
        args.judge = "qwen/qwen3.6-27b"
        original, _, _ = setup(args)
        args.resume = True
        args.judge = args.reward_version = None
        self.assertEqual(setup(args)[0], original)
        self.assertEqual(args.judge, "qwen/qwen3.6-27b")

    def test_train_resume_export(self):
        base, args = self.training_fixture()
        args.reward_version = "mc"
        args.judge = None
        plan, rows, tok = setup(args)
        self.assertEqual(plan["reward"]["version"], "mc")
        self.assertEqual(args.judge, "qwen/qwen4-35b-a3b")
        judge = SimpleNamespace(
            url=ROUTER, complete=AsyncMock(side_effect=[1, 2, 3, 4, 5, ValueError("offline")])
        )
        with self.assertRaises(ExceptionGroup):
            asyncio.run(train(args, rows, tok, judge, plan))
        saved = mx.load(str(args.output / "latest.safetensors"))
        self.assertEqual(saved["optimizer.step"].item(), 1)
        self.assertTrue(
            any(
                mx.any(v != 0).item()
                for k, v in saved.items()
                if k.startswith("master.") and k.endswith("lora_b")
            )
        )
        self.assertFalse(any("embed_tokens" in k or "lm_head" in k for k in saved))
        args.resume = True
        args.reward_version = None
        judge.complete = AsyncMock(return_value=9)
        plan, rows, tok = setup(args)
        asyncio.run(train(args, rows, tok, judge, plan))
        self.assertEqual(self.init.call_args.kwargs["id"], "test-run")
        self.assertEqual([c.args[0]["step"] for c in self.run.log.call_args_list], [1, 2])
        self.assertEqual(judge.complete.await_count, 3)
        merged = olmicro.load(args.output / "step-2")
        self.assertTrue(
            mx.array_equal(merged.lm_head.weight, base.lm_head.weight.astype(mx.bfloat16)).item()
        )
        self.assertEqual(
            read_json(args.output / "step-0002.json")["groups"][0]["replies"][0]["score"], 5
        )
        args.beta = 0
        with self.assertRaises(ValueError):
            setup(args)
