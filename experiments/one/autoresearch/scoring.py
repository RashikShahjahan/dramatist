"""Fixed numerical and performance gates. No MLX, model code or candidate imports."""

import math
from statistics import median

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.size > 0, "Shape mismatch or missing values")
    error = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-8)
    require(math.isfinite(error), "Nonfinite comparison")
    return float(error)


def compare_probe(reference, candidate):
    worst = {}
    limits = {
        "hidden": 0.01,
        "suffix": 0.01,
        "loss": 0.005,
        "grad": 0.02,
        "update": 0.10,
        "adam": 0.05,
    }
    with np.load(reference) as a, np.load(candidate) as b:
        require(set(a) == set(b), "Different probe tensors")
        for key in a:
            kind = key.split("/")[1]
            error = relative(a[key], b[key])
            require(error <= limits[kind], f"{key} relative error {error:.6g}")
            worst[kind] = max(worst.get(kind, 0), error)
    require(worst.keys() == limits.keys(), "Incomplete probes")
    return worst


def compare_profile(a, b):
    require(
        (a["device"], a["kind"], a["length"]) == (b["device"], b["kind"], b["length"]),
        "Profile mismatch",
    )
    require(a["norms"].keys() == b["norms"].keys() and a["norms"], "Missing gradients")
    for key, value in a["norms"].items():
        require(relative(value, b["norms"][key]) <= 0.03, f"Gradient norm drift at {key}")
    require(math.isclose(a["value"], b["value"], rel_tol=0.03, abs_tol=0.01), "Output drift")
    return {"speedup": a["seconds"] / b["seconds"], "peak_ratio": b["peak"] / a["peak"]}


def compare_runs(a, b, steps):
    require(
        a["device"] == b["device"] and a["validation_digest"] == b["validation_digest"],
        "Different device or validation window",
    )
    require(len(a["rows"]) == len(b["rows"]) == steps, "Incomplete run")
    if steps == 4:
        require(a["reload"] and b["reload"], "Missing reload check")
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True), 1):
        require(
            x["step"] == y["step"] == i and x["calls"] == y["calls"] == 10,
            "Wrong update or block count",
        )
        for key in ("targets", "digest", "lr"):
            require(x[key] == y[key], f"Workload changed at step {i}: {key}")
        require(
            relative(x["loss"], y["loss"]) <= (0.005 if i == 1 else 0.03), f"Loss drift at step {i}"
        )
        require(relative(x["moments"], y["moments"]) <= 0.05, f"AdamW drift at step {i}")
    require(relative(a["validation"], b["validation"]) <= 0.03, "Validation drift")


def score(runs):
    """Screen AB, confirm ABBA. A is the current leader. The cold step counts for memory."""
    confirm = len(runs) == 4
    require(len(runs) in (2, 4), "Expected AB or ABBA")
    for run in runs[1:]:
        compare_runs(runs[0], run, 4 if confirm else 2)

    def stats(run):
        times = [row["seconds"] for row in run["rows"][1:]]
        require(all(math.isfinite(t) and t > 0 for t in times), "Invalid timing")
        return median(times), max(row["peak"] for row in run["rows"]), run["swap_growth"]

    data = [stats(run) for run in runs]
    pairs = [(data[0], data[1])]
    if confirm:
        pairs.append((data[3], data[2]))
    speedups = [a[0] / b[0] for a, b in pairs]
    noise = max(data[0][0], data[-1][0]) / min(data[0][0], data[-1][0]) - 1 if confirm else 0
    stable = all(b[1] <= 1.05 * a[1] and b[2] <= a[2] + 256 * 2**20 for a, b in pairs)
    speed = stable and min(speedups) >= 1 + max(0.05, noise)
    memory = min(speedups) >= 0.99 and all(b[1] <= 0.90 * a[1] and b[2] <= a[2] for a, b in pairs)
    outcome = "reject"
    if speed or memory:
        outcome = ("keep" if speed else "memory") if confirm else "promising"
    return {
        "verdict": outcome,
        "speedups": speedups,
        "control_spread": noise,
        "median_seconds": [r[0] for r in data],
        "peak_bytes": [r[1] for r in data],
        "swap_growth": [r[2] for r in data],
    }
