# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mlx==0.32.5", "mlx-lm==0.32.2", "torch==2.11.0", "transformers==5.15.1",
# ]
# ///
"""Check the MLX port against the pinned AllenAI PyTorch model on CPU."""

import argparse
import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from huggingface_hub import snapshot_download
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

import olmicro
import sft

HASHES = {
    "configuration_olmicro.py": "c02d1b5b3c9981464e3e35fe146f297cbf43be3c5406fa7858d645e648bac966",
    "modeling_olmicro.py": "52ca5783cbb2e2d0889dc0b09ab3629d83df81fb70b0f0da3d207f28112a06b1",
    "config.json": "1900e8c4d0650adc1a522f3f1267f33dc3bab0c1dd3bd35e8d8e967861593b45",
    "model.safetensors": "bb77306893c698ce69e17d66c6eb855da8766147bf6ecff74f2b5afdbe31ff9d",
}


def load_models():
    path = Path(
        snapshot_download(
            sft.BASE, revision=sft.REVISION, allow_patterns=[*HASHES, "tokenizer.json"]
        )
    )
    # Only the verification script executes the upstream Python implementation.
    for name, digest in HASHES.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected reference file {name}")
    ref = (
        AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    model = olmicro.load(path)
    model.set_dtype(mx.float32)
    actual = dict(tree_flatten(model.parameters()))
    expected = ref.state_dict()
    if actual.keys() != expected.keys():
        raise AssertionError(actual.keys() ^ expected.keys())
    for name, tensor in expected.items():
        weight = actual[name]
        if name.endswith("conv1d.weight"):
            weight = weight.swapaxes(1, 2)
        if not np.array_equal(np.asarray(weight), tensor.numpy()):
            raise AssertionError(f"Mismatched weights in {name}")
    print(f"Matched all {len(actual)} tensors exactly", flush=True)
    return model, ref, Tokenizer.from_file(str(path / "tokenizer.json"))


def relative_error(a, b):
    # Relative L2 norm, so near-zero individual entries do not dominate.
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


@torch.no_grad()
def verify_forward(model, ref, ids):
    # Compare all hidden states and selected full-vocabulary logits. Avoid
    # materializing a 4096 x 100352 array on the long-context check.
    layers = [ref.model.embed_norm, *ref.model.layers, ref.model.norm]
    states = []
    handles = [
        l.register_forward_hook(lambda m, args, out: states.append(out.numpy())) for l in layers
    ]
    try:
        last = ref.model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    idx = list(range(len(ids)))
    if len(ids) > 257:
        idx = sorted({0, len(ids) - 1, *range(63, len(ids), 64), *range(64, len(ids), 64)})
    logits = ref.lm_head(last[:, idx]).numpy()
    tokens = mx.array([ids])
    backbone = model.model
    h = backbone.embed_norm(backbone.embed_tokens(tokens) * backbone.embed_scale)
    outputs = [h]
    for block in model.layers:
        h = block(h)
        outputs.append(h)
    outputs.append(backbone.norm(h))
    errors = [relative_error(np.asarray(x), y) for x, y in zip(outputs, states, strict=True)]
    actual = np.asarray(model.lm_head(outputs[-1][:, idx]))
    logit_error = float(np.max(np.abs(actual - logits)))
    print(
        f"FP32 n={len(ids)}  logits at {len(idx)} positions  worst layer rel L2 {max(errors):.3g}  "
        f"max logit error {logit_error:.3g}",
        flush=True,
    )
    if not (np.all(np.array(errors) < 1e-4) and logit_error < 0.002):
        raise AssertionError(f"Embedding, block and final norm errors: {errors}")
    return idx, logits


def verify_bf16(model, ids, idx, logits):
    model.set_dtype(mx.bfloat16)
    pred = model.lm_head(model.model(mx.array([ids]))[:, idx]).astype(mx.float32)
    expected = torch.from_numpy(logits)
    observed = torch.tensor(np.asarray(pred))
    kl = torch.nn.functional.kl_div(
        observed.log_softmax(-1), expected.log_softmax(-1), log_target=True, reduction="none"
    ).sum(-1)
    agree = (observed.argmax(-1) == expected.argmax(-1)).float().mean().item()
    print(f"BF16 vs FP32  mean KL {kl.mean().item():.3g}  top-1 agreement {agree:.1%}", flush=True)
    if not kl.mean().item() < 0.02:
        raise AssertionError("Large BF16 prediction drift")


def verify_sft(model, ref, tok):
    """Compare the loss and all gradients for two packed conversations."""
    mx.random.seed(123)
    sft.adapt(model, "A")
    model.set_dtype(mx.float32)
    expected = {
        "model.embed_tokens.weight": ref.model.embed_tokens.weight.requires_grad_(),
        "lm_head.weight": ref.lm_head.weight.requires_grad_(),
    }
    # Keep MLX activation checkpointing on. Disable only dropout so the two
    # frameworks compare the same function. Nonzero B exercises gradients of A.
    for name, layer in model.named_modules():
        if not isinstance(layer, LoRALinear):
            continue
        layer.dropout.eval()
        layer.lora_b = 0.001 * mx.random.normal(layer.lora_b.shape)
        a = torch.tensor(np.asarray(layer.lora_a), requires_grad=True)
        b = torch.tensor(np.asarray(layer.lora_b), requires_grad=True)
        expected[name + ".lora_a"] = a
        expected[name + ".lora_b"] = b

        def add_lora(module, args, output, a=a, b=b):
            return output + (128 / 64) * ((args[0] @ a) @ b)

        ref.get_submodule(name).register_forward_hook(add_lora)

    conversations = [
        [
            "Where did you leave the little blue notebook?",
            "On the windowsill.",
            "I checked the whole kitchen and looked behind the curtains. I even went outside to see if it had fallen off the ledge. Which room was it in?",
            "The upstairs bedroom, behind the plant.",
        ],
        ["What time is it?", "Just past noon."],
    ]
    pack = []
    # Render and label independently of the MLX data loader. Each assistant
    # span starts after its role header and ends with the ChatML terminator.
    reference_loss = 0
    count = 0
    for turns in conversations:
        messages, ids, labels = [], [], []
        for i, content in enumerate(turns):
            role = ("user", "assistant")[i % 2]
            messages.append({"role": role, "content": content})
            header = tok.encode(f"<|im_start|>{role}\n").ids
            body = tok.encode(content + "<|im_end|>").ids
            newline = tok.encode("\n").ids
            ids.extend(header + body + newline)
            labels.extend([-100] * len(header))
            labels.extend(body if i % 2 else [-100] * len(body))
            labels.extend([-100] * len(newline))
        pack.extend(sft.encode(messages, tok, 4096))
        count += sum(y != -100 for y in labels)
        logits = ref(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
        reference_loss += torch.nn.functional.cross_entropy(
            logits[:-1], torch.tensor(labels[1:]), reduction="sum"
        )
    reference_loss.backward()
    loss, grads = nn.value_and_grad(model, sft.pack_loss)(model, pack)
    mx.eval(loss, grads)
    actual = dict(tree_flatten(grads))
    if expected.keys() != actual.keys():
        raise AssertionError(expected.keys() ^ actual.keys())
    errors = {}
    for name, weight in expected.items():
        errors[name] = relative_error(np.asarray(actual[name]), weight.grad.numpy())
    worst = max(errors, key=errors.get)
    gap = abs(loss.item() - reference_loss.item()) / count
    print(
        f"FP32 masked loss/token MLX {loss.item() / count:.7f}  "
        f"PyTorch {reference_loss.item() / count:.7f}  gap {gap:.3g}"
    )
    print(f"{len(errors)} gradients  worst rel L2 {errors[worst]:.3g} at {worst}")
    if not (gap < 1e-4 and all(err < 1e-3 for err in errors.values())):
        raise AssertionError("SFT loss or gradient mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="Also test 4,096 input tokens")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, ref, tok = load_models()
    prompt = tok.encode("The capital of France is").ids
    text = tok.encode(
        "".join(
            f" Day {day}. The tide is coming in. Where should we meet after sunset? "
            f"At the old lighthouse, at {day % 12 + 1} o'clock.\n"
            for day in range(1, 160)
        )
    ).ids
    for n in [len(prompt), 63, 64, 65, 257] + ([4096] if args.long else []):
        ids = (prompt + text)[:n]
        idx, logits = verify_forward(model, ref, ids)
        if n >= 257:
            verify_bf16(model, ids, idx, logits)
            model.set_dtype(mx.float32)
    verify_sft(model, ref, tok)
    print("Olmicro verification passed.")


if __name__ == "__main__":
    main()
