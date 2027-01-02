"""Disposable MLX worker. The parent owns the comparison and promotion decision."""

import json
import math
import runpy
import statistics
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from dramatist.models.olmicro import model as olmicro
from dramatist.training.checkpoint import export
from dramatist.training.loss import window_loss
from dramatist.training.optimizer import lr_factor, make_update
from dramatist.training.reference import BASE, REVISION, reference_hashes, verify_reference
from dramatist.training.trainer import prepare_model, train_step
from experiments.one.journal import load_codec

from .fixtures import fixture, signature


def implementation(source):
    if source is None:
        return None
    module = runpy.run_path(source)
    memory, cache = module["MEMORY_MIB"], module["CACHE_MIB"]
    if not 1024 <= memory <= 8192 or not 0 <= cache <= 1024:
        raise ValueError("Invalid MLX scheduling limits")
    mx.set_memory_limit(memory * 2**20)
    mx.set_cache_limit(cache * 2**20)
    return module["block"]


def architecture(model):
    return {k: (tuple(v.shape), str(v.dtype)) for k, v in tree_flatten(model.parameters())}


def tiny(heads=4):
    return olmicro.Model(
        olmicro.ModelArgs(
            model_type="olmicro",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=65536,
            linear_num_key_heads=heads,
            linear_num_value_heads=heads,
            linear_key_head_dim=128,
            linear_value_head_dim=256,
            linear_conv_kernel_dim=4,
            linear_allow_neg_eigval=True,
            tie_word_embeddings=False,
            attention_bias=False,
            rope_theta=None,
            head_dim=128,
            layer_types=["linear_attention", "full_attention"],
        )
    )


def probe(block, seed, path):
    """Capture all parameter gradients and FP32 AdamW updates on independent probes."""
    arrays = {}
    rng = np.random.default_rng(seed)
    for i, n in enumerate((257, 769)):
        mx.random.seed(seed + i)
        model = tiny(heads=4 if i == 0 else 8)
        prepare_model(model)
        layout = architecture(model)
        master = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
        ids = rng.integers(0, 128, n, dtype=np.int32)
        pos = np.arange(25, n - 1, 7, dtype=np.int32)
        ids2 = ids.copy()
        ids2[n // 2 :] = rng.integers(0, 128, n - n // 2)
        for label, toks in (("hidden", ids), ("suffix", ids2)):
            h = model.model(mx.array(toks)[None], window=True, window_block=block)
            arrays[f"{i}/{label}"] = np.array(h[:, : n // 2].astype(mx.float32))
        if not np.array_equal(arrays[f"{i}/hidden"], arrays[f"{i}/suffix"]):
            raise ValueError("A later token changed a causal prefix")

        def loss(model, ids=ids, pos=pos, block=block):
            # Force the same long-window schedule on the miniature fixture.
            h = model.model(mx.array(ids)[None], window=True, window_block=block)
            logits = model.lm_head(h[0, mx.array(pos)])
            return mx.fast.cross_entropy(logits, mx.array(ids[pos + 1])).sum()

        value, grad = nn.value_and_grad(model, loss)(model)
        update, state = make_update(master)
        after, weights = update(
            master,
            tree_map(lambda g: g.astype(mx.float32), grad),
            mx.array(len(pos)),
            mx.array(5e-5),
        )
        mx.eval(value, grad, after, weights, state)
        if architecture(model) != layout:
            raise ValueError("Parameter layout changed")
        arrays[f"{i}/loss"] = np.array([value.item()])
        change = tree_map(lambda a, b: a - b, after, master)
        for label, tree in (("grad", grad), ("update", change), ("adam", state)):
            for name, v in tree_flatten(tree):
                arrays[f"{i}/{label}/{name}"] = np.array(v.astype(mx.float32))
    np.savez(path, **arrays)
    return {"arrays": len(arrays)}


def pinned():
    path = Path(
        snapshot_download(
            BASE,
            revision=REVISION,
            local_files_only=True,
            token=False,
            allow_patterns=[*reference_hashes("275m"), "tokenizer.json", "tokenizer_config.json"],
        )
    )
    verify_reference(path, "275m")
    model = olmicro.load(path)
    prepare_model(model)
    mx.eval(model.parameters())
    return path, model


def profile(block, seed, kind, length):
    """Measure forward + backward, including gradients to the preceding block."""
    _, model = pinned()
    layer = model.layers[0 if kind == "delta" else 4]
    mx.random.seed(seed)
    shape = (1, length, model.args.hidden_size)
    x, dy = [mx.random.normal(shape, dtype=mx.bfloat16) for _ in range(2)]
    params = layer.parameters()
    mx.eval(x, dy, params)

    def objective(params, x):
        layer.update(params)
        return (block(layer, x) * dy).sum()

    compute = mx.value_and_grad(objective, argnums=(0, 1))
    # Record candidate Python lines reached on the cold pass only. This is
    # dispatch evidence, not a native GPU trace. Never trace measured passes.
    reached = set()

    def trace(frame, event, arg):
        if frame.f_code.co_filename == block.__code__.co_filename:
            if event == "line":
                reached.add(frame.f_lineno)
            return trace

    times = []
    mx.reset_peak_memory()
    for i in range(4):
        mx.synchronize()
        start = time.perf_counter()
        if not i:
            sys.settrace(trace)
        try:
            value, grad = compute(params, x)
        finally:
            if not i:
                sys.settrace(None)
        mx.eval(value, grad)
        mx.synchronize()
        times.append(time.perf_counter() - start)
        if len(times) < 4:
            del grad
    peak = mx.get_peak_memory()
    norms = {k: mx.linalg.norm(v.astype(mx.float32)).item() for k, v in tree_flatten(grad)}
    return {
        "kind": kind,
        "length": length,
        "lines": sorted(reached),
        "cold": times[0],
        "samples": times[1:],
        "seconds": statistics.median(times[1:]),
        "peak": peak,
        "value": value.item(),
        "norms": norms,
    }


def benchmark(block, seed, steps, root):
    path, model = pinned()
    layout = architecture(model)
    codec = load_codec(path / "tokenizer.json")
    windows = [fixture(codec, seed + i) for i in range(steps + 1)]
    master = tree_map(lambda p: p.astype(mx.float32), model.trainable_parameters())
    update, state = make_update(master)
    calls = 0

    def measured(layer, x):
        nonlocal calls
        calls += 1
        return block(layer, x)

    loss_grad = nn.value_and_grad(model, partial(window_loss, window_block=measured))
    rows = []
    for step, row in enumerate(windows[:-1], 1):
        lr = 5e-5 * lr_factor(step, 4)
        calls = 0
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        master, loss, targets = train_step(
            model, loss_grad, [[row]], master, update, state, step, lr
        )
        mx.synchronize()
        elapsed = time.perf_counter() - start
        peak = mx.get_peak_memory()
        if calls != len(model.layers) or architecture(model) != layout:
            raise ValueError("Inactive candidate or changed architecture")
        # Observe the optimizer trajectory outside the timed region. Use FP32
        # moments already materialized by AdamW rather than keeping grads live.
        moments = mx.stack([mx.linalg.norm(v) for k, v in tree_flatten(state) if k.endswith(".m")])
        record = {
            "step": step,
            "seconds": elapsed,
            "peak": peak,
            "targets": targets,
            "loss": loss,
            "digest": signature(row),
            "lr": lr,
            "calls": calls,
            "moments": moments.tolist(),
            "tokens_per_second": len(row[0]) / elapsed,
            "targets_per_second": targets / elapsed,
        }
        print(
            json.dumps({k: v for k, v in record.items() if k != "moments"}, allow_nan=False),
            flush=True,
        )
        rows.append(record)

    del master, state, update, loss_grad
    model.eval()
    valid = windows[-1]
    loss = window_loss(model, [valid]).item() / len(valid[1])
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation")
    if steps == 4:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            dest = Path(temp) / "checkpoint"
            export(model, path, dest, {"research": True})
            del model
            mx.clear_cache()
            restored = olmicro.load(dest)
            restored.eval()
            check = window_loss(restored, [valid]).item() / len(valid[1])
            if architecture(restored) != layout or not math.isclose(loss, check, rel_tol=1e-6):
                raise ValueError("Checkpoint reload mismatch")
    return {
        "rows": rows,
        "validation": loss,
        "validation_digest": signature(valid),
        "reload": steps == 4,
    }


def main():
    spec = json.loads(sys.argv[1])
    output = Path(spec["output"])
    block = implementation(spec["source"])
    job, seed = spec["job"], spec["seed"]
    if job == "check":
        result = probe(block, seed, output.with_suffix(".npz"))
    elif job == "profile":
        result = profile(block, seed, spec["kind"], spec["length"])
    else:
        result = benchmark(block, seed, {"screen": 2, "confirm": 4}[job], output.parent)
    result["device"] = mx.device_info()["device_name"]
    output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
