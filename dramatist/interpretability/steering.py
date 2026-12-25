"""Replay measured deltas into the unprompted parent, never a descendant."""

import asyncio

import numpy as np

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save

from .analysis import norm
from .run import base_path, read_rows, write_rows


def interventions(deltas, seed, *, include_rl=False):
    """Scale each layer's raw delta, without normalizing away its magnitude."""
    depth = len(deltas["prompt"])
    middle = range(depth // 3, depth - depth // 3)
    yield "baseline", {}
    for arm in ("prompt", "sft", "rl") if include_rl else ("prompt", "sft"):
        if arm not in deltas:
            continue
        for alpha in (0.125, 0.25):
            yield f"{arm}-{alpha}", {i: alpha * deltas[arm][i] for i in middle}
    if "sft" in deltas:
        # §7.3 uses all but the last block for random steering (0–34 of 36).
        target = deltas["sft"]
        random = np.random.default_rng(seed).standard_normal(target.shape).astype(np.float32)
        random *= (norm(target) / norm(random))[:, None]
        yield "random-0.25", {i: 0.25 * random[i] for i in range(depth - 1)}


def steer(root, plan, judge, url, *, include_rl=False):
    from tokenizers import Tokenizer

    from .inference import generate, open_model
    from .judge import score
    from .report import render

    summary = read_json(root / "analysis/summary.json")
    if set(summary["directions"]) != {"prompt", *plan["checkpoints"]}:
        raise ValueError("Run analyze again after adding a checkpoint")
    deltas = {}
    for name, sha in summary["directions"].items():
        path = root / "directions" / f"{name}.npy"
        if digest(path) != sha:
            raise ValueError(f"Direction changed since analyze: {name}")
        deltas[name] = np.load(path)
    base = base_path(plan)
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    questions = read_rows(root / "steering-questions.jsonl")
    folder = root / "steering"
    folder.mkdir(exist_ok=True)
    model = None
    # Separate 20-turn mask check (§7.5) shares the first 20 baseline prompts.
    cases = [*interventions(deltas, plan["seed"], include_rl=include_rl), ("direct-prompt", {})]
    rows = []
    for name, additions in cases:
        direct = name == "direct-prompt"
        prompts = questions[:20] if direct else questions
        cache = folder / f"{name}.json"
        source = "sft" if name.startswith("random") else name.split("-")[0]
        settings = {
            "name": name,
            "layers": list(additions),
            "direction": summary["directions"].get(source),
            "seed": plan["seed"] + 200,
        }
        if cache.exists():
            saved = read_json(cache)
            if saved["settings"] != settings or [r["question"] for r in saved["rows"]] != prompts:
                raise ValueError(f"Cached {name} responses do not match this run")
            outputs = saved["rows"]
        else:
            if model is None:
                model = open_model(base)
            print(f"Generating {len(prompts)} responses for {name}", flush=True)
            outputs = generate(
                model,
                tokenizer,
                prompts,
                settings["seed"],
                additions=additions,
                system=plan["system"] if direct else "",
            )
            save(cache, {"settings": settings, "rows": outputs})
        rows.extend({"condition": name, "index": i, **row} for i, row in enumerate(outputs))
    del model
    write_rows(folder / "responses.jsonl", rows)
    if "sft" not in deltas:
        print("SFT steering and norm-matched random control pending --sft")
    if judge:
        asyncio.run(score(folder, rows, plan["system"], judge, url))
    else:
        print("Local generation only. Add --judge to request external scores.")
    render(root, summary)
