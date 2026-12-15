"""Train Moving Castles Zero on Olmicro with MLX-LM. See README.md."""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError
from mlx import nn
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers
from tokenizers import Tokenizer

import olmicro

BASE = "allenai/olmicro-275m-base"
REVISION = "04437a6ce781aa9fbd3063f74d372cf7e1999c06"
DATA = "movingcastles/zero-prod-6k"
# rank, alpha, peak adapter LR. Embeddings and head always use 5e-5.
PRESETS = {
    "A": (64, 128, 5e-5),
    "B": (8, 16, 5e-5),
    "C": (8, 16, 1e-4),
    "D": (16, 32, 1e-4),
}
TARGETS = [
    f"{kind}.{proj}_proj" for kind in ("self_attn", "linear_attn") for proj in ("q", "k", "v", "o")
] + ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TEMPLATE = """{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"""


def encode(messages, tokenizer, length):
    """Return windows of input IDs and positions of supervised next tokens."""
    if not messages or len(messages) % 2:
        raise ValueError("Expected complete user/assistant pairs")
    tokens, targets = [], []
    end = tokenizer.token_to_id("<|im_end|>")
    for i, msg in enumerate(messages):
        role = ("user", "assistant")[i % 2]
        content = msg["content"]
        if msg["role"] != role or not isinstance(content, str) or not content.strip():
            raise ValueError(f"Expected a nonempty {role} message at turn {i + 1}")
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise ValueError("ChatML delimiters in message text")
        tokens.extend(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids)
        start = len(tokens)
        tokens.extend(tokenizer.encode(content, add_special_tokens=False).ids)
        tokens.append(end)
        if role == "assistant":
            # Logit at i predicts token i+1. Include the turn terminator.
            targets.extend(range(start - 1, len(tokens) - 1))
        tokens.extend(tokenizer.encode("\n", add_special_tokens=False).ids)

    ids = np.asarray(tokens, dtype=np.int32)
    positions = np.asarray(targets, dtype=np.int32)
    windows = []
    # Keep a little previous context at a split without double-counting labels.
    left, covered = 0, 0
    while covered < len(ids):
        right = min(left + length, len(ids))
        lo, hi = np.searchsorted(positions, [max(0, covered - 1), right - 1])
        if hi > lo:
            windows.append((ids[left:right], positions[lo:hi] - left))
        covered = right
        left = right - min(256, length // 4)
    return windows


def read_data(path, tokenizer, args):
    rows = []
    with path.open() as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(encode(json.loads(line)["messages"], tokenizer, args.max_length))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if args.limit and len(rows) == args.limit:
                break
    if len(rows) <= args.val_size:
        raise ValueError("Need more conversations than --val-size")
    random.Random(args.seed).shuffle(rows)
    # Split before flattening so windows from one conversation stay together.
    valid = [w for row in rows[: args.val_size] for w in row]
    train = [w for row in rows[args.val_size :] for w in row]
    packs, used = [], 0
    for window in train:
        size = len(window[0])
        if not packs or used + size > args.max_length or not args.pack:
            packs.append([])
            used = 0
        packs[-1].append(window)
        used += size
    print(
        f"{len(rows)} conversations, {len(packs)} training sequences, "
        f"{sum(len(p) for _, p in train):,} training targets, {len(valid)} validation windows"
    )
    return packs, valid


def adapt(model, preset):
    rank, alpha, _ = PRESETS[preset]
    model.freeze()
    linear_to_lora_layers(
        model,
        len(model.layers),
        {
            "rank": rank,
            "scale": alpha / rank,
            "dropout": 0.05,
            "keys": TARGETS,
        },
    )
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.dropout = olmicro.ReplayDropout(0.05)
    model.model.embed_tokens.unfreeze()
    model.lm_head.unfreeze()
    model.set_dtype(mx.bfloat16)
    model.train()
    params = dict(tree_flatten(model.trainable_parameters()))
    if len(params) != 14 * len(model.layers) + 2:
        raise RuntimeError("Unexpected trainable parameters. Check MLX-LM compatibility.")
    print(
        f"Run {preset}, rank {rank}, alpha {alpha}, {sum(p.size for p in params.values()):,} trainable parameters"
    )


def pack_loss(model, pack):
    # Each segment starts with empty attention and DeltaNet states. Only the
    # selected hidden states enter the expensive 100k-way vocabulary projection.
    hidden, labels = [], []
    for ids, pos in pack:
        x = mx.array(ids[:-1])
        # Short Metal vector attention has no backward pass.
        x = mx.pad(x, (0, max(0, 64 - x.size)))
        hidden.append(model.model(x[None])[0, mx.array(pos)])
        labels.append(mx.array(ids[pos + 1]))
    hidden, labels = mx.concatenate(hidden), mx.concatenate(labels)

    def chunk_loss(h, y):
        def cross_entropy(states):
            logits = model.lm_head(states).astype(mx.float32)
            return nn.losses.cross_entropy(logits, y, reduction="sum")

        return checkpoint(model.lm_head, cross_entropy)(h)

    # Bound peak logit memory even when nearly all tokens are supervised.
    return sum(
        chunk_loss(hidden[i : i + 256], labels[i : i + 256]) for i in range(0, len(labels), 256)
    )


def lr_factor(step, total):
    """One-based step. Reach peak after warmup, decay toward zero."""
    warmup = math.ceil(0.05 * total)
    if step <= warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup + 1)))


def export(model, source, dest, metadata):
    """Merge a copy into HF layout so later epochs can keep training LoRA."""
    dest.mkdir(parents=True, exist_ok=False)
    weights = dict(tree_flatten(model.parameters()))
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            for key in ("linear.weight", "lora_a", "lora_b"):
                del weights[f"{name}.{key}"]
            weights[f"{name}.weight"] = layer.fuse().weight
    for name, weight in weights.items():
        if name.endswith("conv1d.weight"):
            weights[name] = weight.swapaxes(1, 2)
    mx.save_safetensors(str(dest / "model.safetensors"), weights, metadata={"format": "pt"})
    for name in (
        "config.json",
        "tokenizer.json",
        "configuration_olmicro.py",
        "modeling_olmicro.py",
    ):
        if (source / name).exists():
            shutil.copyfile(source / name, dest / name)
    tok = json.loads((source / "tokenizer_config.json").read_text())
    tok["eos_token"] = "<|im_end|>"
    (dest / "tokenizer_config.json").write_text(json.dumps(tok, indent=2))
    (dest / "chat_template.jinja").write_text(TEMPLATE)
    (dest / "generation_config.json").write_text(
        json.dumps(
            {
                "eos_token_id": Tokenizer.from_file(str(source / "tokenizer.json")).token_to_id(
                    "<|im_end|>"
                )
            }
        )
    )
    (dest / "training.json").write_text(json.dumps(metadata, default=str, indent=2))
    print(f"Saved merged model to {dest}", flush=True)


def train(args, source, packs, valid):
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    model = olmicro.load(source)
    adapt(model, args.preset)
    rank, alpha, peak = PRESETS[args.preset]
    # Keep FP32 master weights and Adam moments so small BF16 updates accumulate.
    master = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
    adapter_opt, dense_opt = [
        optim.AdamW(0.0, weight_decay=0.0, bias_correction=True) for _ in range(2)
    ]
    optimizer = optim.MultiOptimizer(
        [adapter_opt, dense_opt], [lambda name, _: name.endswith(("lora_a", "lora_b"))]
    )
    loss_grad = nn.value_and_grad(model, pack_loss)
    total = args.epochs * math.ceil(len(packs) / args.batch_size)
    if args.max_steps:
        total = min(total, args.max_steps)
    step = 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(packs)
        model.train()
        for start in range(0, len(packs), args.batch_size):
            batch = packs[start : start + args.batch_size]
            tokens = sum(len(pos) for pack in batch for _, pos in pack)
            grads, loss = None, 0.0
            for pack in batch:
                value, grad = loss_grad(model, pack)
                loss = loss + value
                if grads is None:
                    grads = tree_map(lambda g: g.astype(mx.float32), grad)
                else:
                    grads = tree_map(lambda acc, g: acc + g, grads, grad)
                mx.eval(loss, grads)
                del grad
            mean = loss.item() / tokens
            finite = mx.stack([mx.isfinite(g).all() for _, g in tree_flatten(grads)])
            if not math.isfinite(mean) or not finite.all().item():
                raise FloatingPointError(f"Nonfinite loss or gradients at step {step + 1}")
            step += 1
            scale = lr_factor(step, total)
            adapter_opt.learning_rate = peak * scale
            dense_opt.learning_rate = 5e-5 * scale
            grads = tree_map(lambda g, n=tokens: g / n, grads)
            master = optimizer.apply_gradients(grads, master)
            model.update(tree_map(lambda p: p.astype(mx.bfloat16), master))
            mx.eval(model.trainable_parameters(), master, optimizer.state)
            del grads
            print(
                f"epoch {epoch} step {step}/{total} loss {mean:.4f} targets {tokens} "
                f"LoRA lr {peak * scale:.3g} peak {mx.get_peak_memory() / 1e9:.2f} GB",
                flush=True,
            )
            if step == total:
                break

        model.eval()
        val_loss = None
        if valid:
            val_loss = sum(pack_loss(model, [w]).item() for w in valid) / sum(
                len(w[1]) for w in valid
            )
            print(f"validation loss {val_loss:.4f}")
        dest = args.output / (
            f"epoch-{epoch}" if start + len(batch) >= len(packs) else f"step-{step}"
        )
        export(
            model,
            source,
            dest,
            {
                **vars(args),
                "epoch": epoch,
                "step": step,
                "validation_loss": val_loss,
                "rank": rank,
                "alpha": alpha,
                "lora_lr": peak,
                "dense_lr": 5e-5,
                "base": str(args.model or BASE),
                "revision": None if args.model else REVISION,
                "targets": TARGETS,
            },
        )
        if step == total:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="A")
    parser.add_argument("--model", type=Path, help="Local Olmicro checkpoint folder")
    parser.add_argument("--data", type=Path, help="Local messages JSONL instead of Zero on HF")
    parser.add_argument("--output", type=Path, help="New directory (default runs/<preset>)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Sequences per update, accumulated one at a time"
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val-size", type=int, default=0, help="Hold out this many conversations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Read only the first N conversations")
    parser.add_argument(
        "--max-steps", type=int, help="Cap optimizer updates and shorten the schedule"
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 64 <= args.max_length <= 65536:
        parser.error("Use positive epochs and batch size, and a length between 64 and 65536")
    if args.val_size < 0 or any(n is not None and n < 1 for n in (args.limit, args.max_steps)):
        parser.error("Use nonnegative val-size and positive limit/max-steps")
    args.output = args.output or Path("runs") / args.preset
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose a fresh --output directory. {args.output} is in use.")
    try:
        path = args.data or Path(hf_hub_download(DATA, "train.jsonl", repo_type="dataset"))
    except GatedRepoError:
        parser.error(
            f"Request access at https://huggingface.co/datasets/{DATA} and run "
            "'hf auth login', or pass --data /path/to/train.jsonl"
        )
    source = args.model or Path(
        snapshot_download(
            BASE,
            revision=REVISION,
            allow_patterns=[
                "model.safetensors",
                "config.json",
                "tokenizer*.json",
                "*_olmicro.py",
            ],
        )
    )
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    if any(tokenizer.token_to_id(t) is None for t in ("<|im_start|>", "<|im_end|>")):
        parser.error("Tokenizer must include the ChatML special tokens")
    packs, valid = read_data(path, tokenizer, args)
    train(args, source, packs, valid)


if __name__ == "__main__":
    main()
