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
            self.assertGreater(metadata.call_args.args[-1]["validation_loss"], 0)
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
                self.assertEqual(model_reference(args.size)[0], f"allenai/olmicro-{size}-base")
                if flags:
                    self.assertEqual(args.micro_tokens, args.max_length)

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
