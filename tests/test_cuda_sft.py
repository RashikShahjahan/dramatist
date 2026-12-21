"""Exercise the Modal trainer on CPU without network or Modal credentials."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from dramatist.cli.train import parse_args
from dramatist.training import cuda
from dramatist.training.dataset import groups_for_pack
from dramatist.training.reference import MODELS, model_reference


class Backbone(nn.Embedding):
    def forward(self, input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids).cumsum(1))


class HybridBackbone(nn.Module):
    """Small stand-in exercising both sets of Olmicro projection names."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 8)
        self.layers = nn.ModuleList()
        for kind in ("self_attn", "linear_attn"):
            block = nn.Module()
            attention = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(attention, name, nn.Linear(8, 8, bias=False))
            if kind == "linear_attn":
                attention.g_proj = nn.Linear(8, 8, bias=False)
            setattr(block, kind, attention)
            block.mlp = nn.Module()
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(block.mlp, name, nn.Linear(8, 8, bias=False))
            self.layers.append(block)

    def forward(self, input_ids, use_cache):
        h = self.embed_tokens(input_ids)
        for block in self.layers:
            a = block.self_attn if hasattr(block, "self_attn") else block.linear_attn
            h = h + a.o_proj(a.q_proj(h) + a.k_proj(h) + a.v_proj(h))
            h = h + block.mlp.down_proj(block.mlp.gate_proj(h) * block.mlp.up_proj(h))
        return SimpleNamespace(last_hidden_state=h)


class CudaSFTTest(unittest.TestCase):
    def setUp(self):
        self.init = self.enterContext(patch("wandb.init"))
        self.run = self.init.return_value.__enter__.return_value
        self.run.disabled = False
        self.run.id = "test-run"
        torch.manual_seed(5)
        self.model = nn.Module()
        self.model.model = Backbone(10, 8)
        self.model.lm_head = nn.Linear(8, 10, bias=False)
        self.windows = [
            (np.array([1, 2, 3, 4], np.int32), np.array([0, 2], np.int32)),
            (np.array([4, 1, 5], np.int32), np.array([1], np.int32)),
        ]

    def test_chunked_loss_and_gradients(self):
        model = self.model
        loss = cuda.group_loss(model, 64, self.windows, chunk_size=2)
        actual = torch.autograd.grad(loss, list(model.parameters()))
        expected = 0
        for ids, pos in self.windows:
            h = model.model(torch.tensor(ids[None, :-1]), False).last_hidden_state
            expected += nn.functional.cross_entropy(
                model.lm_head(h[0, pos]), torch.tensor(ids[pos + 1]).long(), reduction="sum"
            )
        torch.testing.assert_close(loss, expected)
        for a, b in zip(
            actual, torch.autograd.grad(expected, list(model.parameters())), strict=True
        ):
            torch.testing.assert_close(a, b)

    def test_update_and_export(self):
        self.assertEqual(len(list(groups_for_pack(self.windows, 64))), 2)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                seed=42,
                lora=False,
                size="275m",
                epochs=2,
                batch_size=1,
                max_steps=1,
                micro_tokens=64,
                learning_rate=0.01,
                output=Path(tmp),
            )
            before = self.model.lm_head.weight.clone()
            commit = Mock()
            with (
                patch.object(cuda, "load_model", return_value=self.model),
                patch.object(torch.cuda, "get_device_name", return_value="CPU"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                patch.object(cuda, "write_metadata") as metadata,
            ):
                cuda.train(args, args.output, [self.windows, self.windows], self.windows, commit)
            self.assertFalse(torch.equal(before, self.model.lm_head.weight))
            self.assertTrue((args.output / "step-1/model.safetensors").exists())
            self.assertIsNone(metadata.call_args.args[-1]["validation_loss"])
            commit.assert_called_once_with()

    def test_modal_sizes(self):
        self.assertEqual(set(MODELS), {"275m", "450m", "810m", "1.4b", "2.7b"})
        for size in MODELS:
            for flags in ([], ["--lora"]):
                args, _ = parse_args(
                    ["--size", size.upper(), "--data", "local.jsonl", *flags], modal=True
                )
                self.assertEqual(args.size, size)
                self.assertEqual(args.lora, bool(flags))
                expected_lr = 1e-3 if size == "450m" and flags else 5e-5
                self.assertEqual(args.learning_rate, expected_lr)
                self.assertEqual(model_reference(args.size)[0], f"allenai/olmicro-{size}-base")
                if flags:
                    self.assertEqual(args.micro_tokens, args.max_length)

    def test_450m_lora_learning_rate_override(self):
        args, _ = parse_args(
            ["--size", "450m", "--lora", "--data", "local.jsonl", "--learning-rate", "5e-5"],
            modal=True,
        )
        self.assertEqual(args.learning_rate, 5e-5)

    def test_olmicro_lora_update_and_dense_reload(self):
        model = self.model
        model.model = HybridBackbone()
        model.gradient_checkpointing_enable = Mock()
        dense = copy.deepcopy(model).eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                lora=True,
                size="810m",
                max_length=64,
                seed=42,
                epochs=2,
                batch_size=1,
                max_steps=None,
                micro_tokens=64,
                learning_rate=0.01,
                output=Path(tmp),
            )
            with (
                patch.object(cuda, "load_model", return_value=model),
                patch.object(torch.cuda, "get_device_name", return_value="CPU"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                patch.object(cuda, "write_metadata") as metadata,
            ):
                cuda.train(args, args.output, [self.windows], self.windows, Mock())
            info = metadata.call_args.args[-1]
            self.assertEqual((info["rank"], info["alpha"], info["dropout"]), (64, 128, 0.05))
            self.assertEqual(info["method"], "lora_sft")
            self.assertEqual(len([p for p in model.parameters() if p.requires_grad]), 30)
            self.assertEqual(info["base"], "allenai/olmicro-810m-base")
            self.assertFalse(model.model.layers[1].linear_attn.g_proj.weight.requires_grad)
            model.gradient_checkpointing_enable.assert_called_once()
            for key in ("model.embed_tokens.weight", "lm_head.weight"):
                self.assertFalse(torch.equal(before[key], model.state_dict()[key]))
            q = model.model.layers[0].self_attn.q_proj
            self.assertFalse(q.base.weight.requires_grad)
            torch.testing.assert_close(
                q.base.weight, before["model.layers.0.self_attn.q_proj.weight"]
            )
            self.assertGreater(q.b.weight.abs().sum().item(), 0)
            from safetensors.torch import load_file

            dense.load_state_dict(load_file(args.output / "epoch-2/model.safetensors"))
            ids = torch.tensor([[1, 2, 3]])
            with torch.no_grad():
                torch.testing.assert_close(
                    model.lm_head(model.model(ids, False).last_hidden_state),
                    dense.lm_head(dense.model(ids, False).last_hidden_state),
                )

    def test_recovery_replays_dropout_and_optimizer(self):
        from safetensors.torch import load_file

        self.model.model = HybridBackbone()
        self.model.gradient_checkpointing_enable = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                seed=42,
                lora=True,
                size="450m",
                max_length=64,
                epochs=2,
                batch_size=1,
                max_steps=None,
                micro_tokens=64,
                learning_rate=0.001,
                check_every=2,
                check_windows=1,
                resume=False,
                output=root / "reference",
            )

            def run(commit):
                with (
                    patch.object(cuda, "load_model", return_value=copy.deepcopy(self.model)),
                    patch.object(torch.cuda, "get_device_name", return_value="CPU"),
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                    patch.object(cuda, "write_metadata"),
                ):
                    packs = [self.windows, self.windows[:1], self.windows[1:]]
                    cuda.train(args, root, packs, self.windows, commit)

            args.output.mkdir()
            run(Mock())
            args.output = root / "interrupted"
            args.output.mkdir()
            with self.assertRaises(InterruptedError):
                run(Mock(side_effect=InterruptedError))
            args.resume = True
            run(Mock())
            self.assertEqual(self.init.call_args.kwargs["id"], "test-run")
            logs = [call.args[0] for call in self.run.log.call_args_list]
            self.assertEqual(len(logs), 12)
            for history in (logs[:6], logs[6:]):
                self.assertEqual([c["step"] for c in history], list(range(1, 7)))
                self.assertEqual(
                    [c["step"] for c in history if "validation/sample_loss" in c], [2, 3, 4, 6]
                )
                self.assertEqual([c["step"] for c in history if "validation/loss" in c], [3, 6])
            ref = load_file(root / "reference/epoch-2/model.safetensors")
            got = load_file(root / "interrupted/epoch-2/model.safetensors")
            for key in ref:
                torch.testing.assert_close(got[key], ref[key], rtol=0, atol=0)

    def test_sample_regression_does_not_trigger_full_validation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cuda, "evaluate", return_value=2.0) as evaluate,
        ):
            args = SimpleNamespace(output=Path(tmp), check_windows=1, micro_tokens=64)
            self.assertEqual(
                cuda.check_validation(self.model, args, self.windows, full=False), (2.0, None)
            )
            evaluate.assert_called_once_with(self.model, self.windows[:1], 64)

    def test_trial_preserves_schedule_and_only_replaces_leader(self):
        from safetensors.torch import load_file

        self.model.model = HybridBackbone()
        self.model.gradient_checkpointing_enable = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                seed=42,
                lora=True,
                size="450m",
                max_length=64,
                epochs=1,
                batch_size=1,
                max_steps=None,
                micro_tokens=64,
                learning_rate=0.001,
                check_every=1,
                check_windows=1,
                resume=False,
                output=root / "baseline",
            )

            def run(**kwargs):
                args.output.mkdir(exist_ok=True)
                with (
                    patch.object(cuda, "load_model", return_value=copy.deepcopy(self.model)),
                    patch.object(torch.cuda, "get_device_name", return_value="CPU"),
                    patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                    patch.object(cuda, "write_metadata"),
                ):
                    packs = [self.windows, self.windows[:1], self.windows[1:]]
                    return cuda.train(args, root, packs, self.windows, Mock(), **kwargs)

            run()
            args.output = root / "trial"
            history = run(trial_steps=2)
            self.assertEqual([row["step"] for row in history], [1, 2])
            self.assertTrue(all(row["validation_loss"] is None for row in history))
            self.assertFalse((args.output / "epoch-1").exists())
            args.output = root / "other"
            args.learning_rate = 0.002
            run(trial_steps=2, best_loss=0.0)
            args.output = root / "best"
            args.learning_rate = 0.001
            args.resume = True
            run()
            expected = load_file(root / "baseline/epoch-1/model.safetensors")
            actual = load_file(root / "best/epoch-1/model.safetensors")
            for name, weight in expected.items():
                torch.testing.assert_close(weight, actual[name], rtol=0, atol=0)
