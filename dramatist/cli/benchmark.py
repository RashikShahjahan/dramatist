"""Time synchronized Olmicro backbone inference and SFT forward + backward."""

import argparse
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx import nn

from dramatist import training as sft
from dramatist.models.olmicro import model as olmicro


def measure(name, fn, tokens, repeats):
    times = []
    peak = 0
    for i in range(repeats + 1):
        mx.reset_peak_memory()
        start = time.perf_counter()
        result = fn()
        mx.eval(result)
        elapsed = time.perf_counter() - start
        if i:
            times.append(elapsed)
            peak = max(peak, mx.get_peak_memory())
        if isinstance(result, tuple) and not np.isfinite(result[0].item()):
            raise FloatingPointError("Nonfinite loss")
        del result
    seconds = statistics.median(times)
    print(
        f"{name:25s} {seconds * 1000:8.1f} ms  {tokens / seconds:7.0f} tokens/s  "
        f"{peak / 1e9:.2f} GB peak",
        flush=True,
    )


def profile(model, n, repeats):
    """Profile one instance of each major component, including input gradients."""
    sft.adapt(model, "A")
    for module in model.modules():
        if isinstance(module, olmicro.ReplayDropout):
            module._key = mx.random.key(42)
    x = mx.random.normal((1, n, model.args.hidden_size), dtype=mx.bfloat16)
    labels = mx.random.randint(0, model.args.vocab_size, (n // 2,))
    mx.eval(x, labels, model.parameters())

    def component(name, layer, inputs, fn=None):
        def loss(params, h):
            layer.update(params)
            return (fn or layer)(h).sum()

        params = layer.trainable_parameters()
        grad = mx.value_and_grad(loss, argnums=(0, 1))
        measure(name, lambda: grad(params, inputs), n, repeats)

    linear = next(layer for layer in model.layers if "linear_attn" in layer)
    full = next(layer for layer in model.layers if "self_attn" in layer)
    component("MLP", linear.mlp, x)
    component("DeltaNet", linear.linear_attn, x)
    component("Full attention", full.self_attn, x)
    component("DeltaNet block", linear, x)
    component("Recomputed block", linear, x, lambda h: olmicro.checkpoint_block(linear, h))
    component(
        "Head + loss (50% targets)",
        model.lm_head,
        x[0, : n // 2],
        lambda h: mx.fast.cross_entropy(model.lm_head(h), labels),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 4096])
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument(
        "--profile",
        type=int,
        metavar="TOKENS",
        help="Time individual training components at this length",
    )
    args = parser.parse_args()
    if min(args.lengths) < 2 or min(args.repeats, args.segments) < 1:
        parser.error("Use lengths >= 2 and positive repeats and segments")
    print(mx.device_info()["device_name"])
    path = args.model or Path(
        snapshot_download(
            sft.BASE,
            revision=sft.REVISION,
            allow_patterns=["config.json", "model.safetensors"],
            local_files_only=True,
        )
    )
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(42)
    model = olmicro.load(path)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    if args.profile is not None:
        if args.profile < 64:
            parser.error("--profile requires at least 64 tokens for attention gradients")
        profile(model, args.profile, args.repeats)
        return
    rng = np.random.default_rng(42)

    def window(n):
        ids = rng.integers(0, model.args.vocab_size, n, dtype=np.int32)
        return ids, np.arange(n // 2 - 1, n - 1, dtype=np.int32)

    for n in args.lengths:
        x = mx.array(window(n)[0])[None]
        measure(f"backbone {n}", lambda x=x: model.model(x), n, args.repeats)
    sft.adapt(model, "A")
    mx.eval(model.parameters())
    grad = nn.value_and_grad(model, sft.pack_loss)
    for count, n in [(1, n) for n in args.lengths] + [(args.segments, args.lengths[0])]:
        pack = [window(n) for _ in range(count)]
        measure(f"SFT {count} x {n}", lambda pack=pack: grad(model, pack), count * n, args.repeats)


if __name__ == "__main__":
    main()
