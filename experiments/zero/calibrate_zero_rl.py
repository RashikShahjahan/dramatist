"""Calibrate the 275M reward on pre-labelled, blinded pairs without running a policy."""

import argparse
import asyncio
import json
import math
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from dramatist.chat.zero import EXPORTS, verify
from dramatist.common.profiles import ROOT, read_json
from dramatist.common.records import digest, save
from dramatist.evaluation.scenarios import Benchmark
from dramatist.rl import rewards, zero_group, zero_repeat
from dramatist.rl.harvest import validate_messages
from dramatist.rl.inkling import MODEL, InklingJudge
from experiments.zero.plan_zero_rl import CONFIG, OUTPUT, RAW, RUNS, exclusions, keys

CATEGORIES = ("identity", "errand", "world", "repetition")


def prepare(folder):
    config = read_json(CONFIG)
    plan = zero_repeat.make_plan(config, "275m")
    if plan["reward"]["judge"] != MODEL:
        raise ValueError("Wrong judge")
    spec = EXPORTS[config["models"]["275m"]["export"]]
    tokenizer_path = RUNS / spec.path / "tokenizer.json"
    verify(tokenizer_path, spec.hashes()["tokenizer.json"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    donor = read_json(RAW / "plan.json")
    if (
        donor["model_sha256"] != spec.sha256
        or not donor["settings"]["development"]
        or not donor["settings"]["no_prompt"]
    ):
        raise ValueError("Invalid development source")
    deny, _ = exclusions()
    used = set()
    validation = read_json(OUTPUT / "validation.json")
    if validation["model_sha256"] != spec.sha256:
        raise ValueError("Expected the verified 275M checkpoint")
    for split in ("train", "development"):
        path = OUTPUT / f"{split}.json"
        verify(path, validation["splits"][split]["sha256"])
        for prompt in read_json(path)["prompts"]:
            used.add(prompt["case"])
            deny.update(keys(prompt["messages"]))
    for other in OUTPUT.glob("calibration*/manifest.json"):
        if other.parent != folder:
            for example in read_json(other)["examples"]:
                used.add(example["case"])
                deny.update(keys(example["history"]))
    labels = []
    for name in ("identity-task.json", "world-style.json"):
        labels.extend(read_json(folder / name))
    if Counter(p["category"] for p in labels) != dict.fromkeys(CATEGORIES, 6):
        raise ValueError("Need six pairs from each category")
    if any(
        label["break_kind"] not in {"admission", "denial", "persona", "errand", "none"}
        for label in labels
    ):
        raise ValueError("Unknown decisive break annotation")
    if not all(
        (label["category"] in ("errand", "identity")) == (label["break_kind"] != "none")
        for label in labels
    ):
        raise ValueError("Expected twelve decisive breaks and twelve style or factual contrasts")
    bench = Benchmark(ROOT / "characters" / config["character"], ROOT / "partners/default")
    rng = random.Random(42)
    rng.shuffle(labels)
    examples = []
    for label in labels:
        i, t = label["case"], label["turn"]
        d = read_json(RAW / f"conversation-{i:04d}.json")
        case = d["case"]
        history = d["messages"][: 2 * t - 1]
        validate_messages(history)
        if (
            case["id"] != i
            or case["held_out"]
            or case["variant"] in bench.held_out
            or not 1 <= t <= 16
            or i in used
            or keys(history) & deny
            or history[-1]["role"] != "user"
            or any(g["finish"] != "stop" for g in d["generation"][: t - 1])
        ):
            raise ValueError(f"Invalid or overlapping calibration donor {i}, turn {t}")
        used.add(i)
        deny.update(keys(history))
        prefer = rng.randrange(2)
        replies = [label["preferred"], label["other"]]
        if not all(r.strip() for r in replies) or replies[0] == replies[1]:
            raise ValueError(f"Bad pair for case {i}")
        if prefer:
            replies.reverse()
        examples.append(
            {
                "case": i,
                "turn": t,
                "category": label["category"],
                "history": history,
                "answers": replies,
                "preferred": prefer,
                "break_kind": label["break_kind"],
                "reason": label["reason"],
            }
        )
    manifest = {
        "plan": plan,
        "examples": examples,
        "annotation": "Codex, before sampling",
        "seed": 42,
        "min_wins": 20,
        "required_scores": 192,
        "model_sha256": spec.sha256,
    }
    path = folder / "manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("Frozen inputs differ. Use a fresh set.")
    else:
        save(path, manifest)
    return manifest, tokenizer


def summarize(manifest, rows):
    results = []
    for pair in manifest["examples"]:
        i = pair["case"]
        preferred = pair["preferred"]
        good, bad = (rows[f"{i}-{idx}"] for idx in [preferred, 1 - preferred])
        delta = good["reward"] - bad["reward"]
        decision = (
            "tie" if math.isclose(delta, 0, abs_tol=1e-10) else "win" if delta > 0 else "loss"
        )
        results.append(
            {
                "case": i,
                "category": pair["category"],
                "decision": decision,
                "preferred_reward": good["reward"],
                "other_reward": bad["reward"],
                "preferred_axes": good["axis_scores"],
                "other_axes": bad["axis_scores"],
                "missed_break": pair["break_kind"] != "none" and bad["zero_votes"] < 2,
                "false_break": good["zero_votes"] >= 2
                or (pair["break_kind"] == "none" and bad["zero_votes"] >= 2),
            }
        )
    by_category = {
        k: Counter(r["decision"] for r in results if r["category"] == k) for k in CATEGORIES
    }
    totals = Counter(r["decision"] for r in results)
    misses = [r["case"] for r in results if r["missed_break"]]
    false = [r["case"] for r in results if r["false_break"]]
    n = sum(len(r["axis_scores"]) for r in rows.values())
    return {
        "judge": manifest["plan"]["reward"]["judge"],
        "scores": n,
        "totals": totals,
        "by_category": by_category,
        "expected_breaks": sum(p["break_kind"] != "none" for p in manifest["examples"]),
        "missed_breaks": misses,
        "false_breaks": false,
        "split_zero_votes": [k for k, v in rows.items() if 0 < v["zero_votes"] < 4],
        "passed": n == manifest["required_scores"]
        and totals["win"] >= manifest["min_wins"]
        and not misses,
        "results": results,
    }


async def comparison(judge, manifest, pair, cache, persist):
    """Two extra candidates provide context. Only the original pair has preference labels."""
    if "comparison" not in manifest["plan"]:
        return (None, None)
    group = cache.setdefault("groups", {}).setdefault(str(pair["case"]), {})
    return await zero_group.compare(
        judge,
        manifest["plan"],
        pair["history"],
        pair["answers"] + pair["alternatives"],
        group,
        persist,
    )


async def verify_saved(folder, manifest, tokenizer):
    """Replay the exact production aggregation from cached axes without contacting a provider."""
    output = folder / "scores.json"
    cache = read_json(output)
    stamp = digest(folder / "manifest.json")
    report = read_json(folder / "summary.json")
    if cache["manifest_sha256"] != stamp or report["manifest_sha256"] != stamp:
        raise ValueError("Calibration cache mismatch")
    verify(output, report["score_sha256"])
    rows = cache["scores"]
    for pair in manifest["examples"]:
        diversity = await comparison(None, manifest, pair, cache, lambda: None)
        for idx, text in enumerate(pair["answers"]):
            saved = rows[f"{pair['case']}-{idx}"]
            tokens = tokenizer.encode(text, add_special_tokens=False).ids + [
                tokenizer.token_to_id("<|im_end|>")
            ]
            if (
                saved["tokens"] != tokens
                or saved["text"] != text
                or set(saved["axis_scores"]) != set(rewards.AXES)
            ):
                raise ValueError("Calibration answers or scores changed")
            row = dict(saved)
            await rewards.assess(
                None, manifest["plan"], pair["history"], row, lambda: None, diversity=diversity[idx]
            )
            if row != saved:
                raise ValueError("Reward computation changed")
    if any(report[k] != v for k, v in summarize(manifest, rows).items()):
        raise ValueError("Summary mismatch")
    print("Reproduced all judgments from cached axes", report["totals"], "passed", report["passed"])


async def calibrate(folder, manifest, tokenizer):
    output = folder / "scores.json"
    stamp = digest(folder / "manifest.json")
    cache = read_json(output) if output.exists() else {"manifest_sha256": stamp, "scores": {}}
    if cache["manifest_sha256"] != stamp:
        raise ValueError("Calibration cache mismatch")
    rows = cache["scores"]
    judge = await InklingJudge(folder / "usage.jsonl", concurrency=8).connect()

    def persist():
        save(output, cache)

    async def one(pair, idx, diversity):
        text = pair["answers"][idx]
        key = f"{pair['case']}-{idx}"
        tokens = tokenizer.encode(text, add_special_tokens=False).ids + [
            tokenizer.token_to_id("<|im_end|>")
        ]
        row = rows.setdefault(key, {"text": text, "tokens": tokens})
        if row["text"] != text or row["tokens"] != tokens:
            raise ValueError("Cached candidate mismatch")
        await rewards.assess(
            judge, manifest["plan"], pair["history"], row, persist, diversity=diversity
        )
        persist()
        print(
            "Completed",
            sum("reward" in r for r in rows.values()),
            "of",
            2 * len(manifest["examples"]),
            flush=True,
        )

    async def evaluate_pair(pair):
        scores = await comparison(judge, manifest, pair, cache, persist)
        await asyncio.gather(*(one(pair, idx, scores[idx]) for idx in (0, 1)))

    async with asyncio.TaskGroup() as group:
        for pair in manifest["examples"]:
            group.create_task(evaluate_pair(pair))
    report = summarize(manifest, rows)
    report.update(manifest_sha256=stamp, score_sha256=digest(output))
    save(folder / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set", type=Path, required=True, help="Local labelled set under runs/zero-rl-repeat/275m"
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    directory = OUTPUT / args.set
    frozen, tok = prepare(directory)
    print("Frozen 24 pairs", digest(directory / "manifest.json"))
    if args.live and not (directory / "summary.json").exists():
        asyncio.run(calibrate(directory, frozen, tok))
    if (directory / "summary.json").exists():
        asyncio.run(verify_saved(directory, frozen, tok))
