"""Paired, question-level comparisons of post-block mean residuals."""

from itertools import combinations
from pathlib import Path

import numpy as np

from dramatist.common.records import save

from .run import base_path, checkpoint, digest


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cosine(x, y):
    denom = norm(x) * norm(y)
    if (denom == 0).any():
        raise ValueError("Cannot compare a zero-length direction")
    return np.clip((x * y).sum(axis=-1) / denom, -1, 1)


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return {
        "low": low.tolist(),
        "high": high.tolist(),
        "mean_interval": np.percentile(values.mean(axis=1), [2.5, 97.5]).tolist(),
    }


def compare(states, seed, resamples):
    """Use identical partitions for all arms so each delta stays paired."""
    n, layers, width = states["base"].shape
    if n < 2 or n % 2:
        raise ValueError("Split halves require an even number of questions")
    rng = np.random.default_rng(seed)
    weights = np.full((resamples, n), -1 / n)
    for row in weights:
        row[rng.permutation(n)[: n // 2]] = 1 / n
    means, offsets, noise = {}, {}, {}
    for name, x in states.items():
        if x.shape != (n, layers, width) or not np.isfinite(x).all():
            raise ValueError(f"Invalid activation tensor for {name}")
        means[name] = x.mean(axis=0, dtype=np.float64)
        # The two half means are the full mean +/- this signed offset.
        offsets[name] = (weights @ x.reshape(n, -1)).reshape(resamples, layers, width)
        noise[name] = interval(2 * norm(offsets[name]) / norm(means[name]))
    base = means["base"]
    deltas = {k: v - base for k, v in means.items() if k != "base"}
    arms = {}
    for name, delta in deltas.items():
        shift = offsets[name] - offsets["base"]
        arms[name] = {
            "normalized_l2": (norm(delta) / norm(base)).tolist(),
            "cosine_to_base": cosine(means[name], base).tolist(),
            "split_half_cosine": interval(cosine(delta + shift, delta - shift)),
        }
    agreement = {
        f"{a} vs {b}": cosine(deltas[a], deltas[b]).tolist() for a, b in combinations(deltas, 2)
    }
    return {
        "questions": n,
        "resamples": resamples,
        "noise": noise,
        "conditions": arms,
        "direction_cosines": agreement,
    }, deltas


def weight_comparison(base, child):
    """Compare stored embedding and output rows in FP32, before inference casting."""
    import mlx.core as mx

    tensors = [mx.load(str(path / "model.safetensors")) for path in (base, child)]
    report = {}
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        a, b = (t[key] for t in tensors)
        if a.shape != b.shape:
            raise ValueError(f"Mismatched shapes for {key}")
        chunks = []
        for start in range(0, len(a), 2048):
            x, y = [np.asarray(t[start : start + 2048].astype(mx.float32)) for t in (a, b)]
            denom = norm(x) * norm(y)
            rows = np.divide((x * y).sum(-1), denom, out=np.zeros_like(denom), where=denom > 0)
            rows[(norm(x) == 0) & (norm(y) == 0)] = 1
            chunks.append(np.clip(rows, -1, 1))
        scores = np.concatenate(chunks)
        report[key] = {
            "rows": len(scores),
            "mean_cosine": float(scores.mean(dtype=np.float64)),
            "below_099": int((scores < 0.99).sum()),
        }
    return report


def analyze(root, plan):
    from .report import render

    names = ["base", "prompt", *plan["checkpoints"]]
    states = {name: np.load(root / "activations" / f"{name}.npy") for name in names}
    if states["base"].shape != (200, plan["layers"], plan["width"]):
        raise ValueError("Expected one activation per question and layer")
    summary, deltas = compare(states, plan["seed"], plan["resamples"])
    summary["weights"] = {}
    if plan["checkpoints"]:
        base = base_path(plan)
        for name, info in plan["checkpoints"].items():
            child = Path(info["path"])
            if checkpoint(child) != info["sha256"]:
                raise ValueError(f"Changed {name} checkpoint")
            summary["weights"][name] = weight_comparison(base, child)
    folder = root / "directions"
    folder.mkdir(exist_ok=True)
    summary["directions"] = {}
    for name, delta in deltas.items():
        path = folder / f"{name}.npy"
        np.save(path, delta.astype(np.float32))
        summary["directions"][name] = digest(path)
    (root / "analysis").mkdir(exist_ok=True)
    save(root / "analysis/summary.json", summary)
    render(root, summary)
