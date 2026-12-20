"""Score saved Zero replies individually without generating new dialogue."""

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import httpx2 as httpx

from dramatist.common.endpoints import ROUTER, Endpoint
from dramatist.common.profiles import read_json, resolve
from dramatist.common.records import record_path, save
from dramatist.evaluation.metrics import summarize
from dramatist.evaluation.reply import (
    CHECK_SCHEMA,
    DIMENSIONS,
    SCHEMA,
    annotation,
    check_break,
    judge_reply,
    parse,
    rubric,
    verification_prompt,
    verify_reply,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output, model):
    original = read_json(source / "plan.json")
    if original["character"] not in ("zero", "zero-rebuild"):
        raise ValueError("Reply v2 currently targets Zero")
    character = resolve("characters", original["character"])
    for name in ["control.md", "evaluation/facts.md", "graph.json"]:
        if digest(character / name) != original["character_sha256"][name]:
            raise ValueError(f"Character reference changed: {name}")
    turns = original["settings"]["turns"]
    records = {}
    plan = {
        "protocol": "zero-reply-v2",
        "judge": model,
        "judge_url": ROUTER,
        "system": rubric(character),
        "schema": SCHEMA,
        "source_plan": digest(source / "plan.json"),
        "files": {},
    }
    for i, case in enumerate(original["cases"]):
        if case["id"] != i:
            raise ValueError("Expected sequential case IDs")
        path = record_path(source, case)
        record = read_json(path)
        if (
            record["case"] != case
            or len(record["messages"]) != 2 * turns
            or len(record["generation"]) != turns
        ):
            raise ValueError(f"Incomplete dialogue in {path}")
        for j, m in enumerate(record["messages"]):
            if m["role"] != ("user", "assistant")[j % 2] or not isinstance(m["content"], str):
                raise ValueError(f"Invalid message in {path}")
        records[i] = {k: record[k] for k in ["case", "messages", "generation"]}
        plan["files"][path.name] = digest(path)
    if not records or turns < 1:
        raise ValueError("Empty dataset")
    manifest = output / "plan.json"
    if output.exists():
        if not manifest.exists() or read_json(manifest) != plan:
            raise ValueError(
                "Use a fresh output or resume with matching transcripts, judge and rubric"
            )
    else:
        output.mkdir(parents=True)
        save(manifest, plan)
    return records, turns, character, plan


async def score_batch(
    folder, keys, records, system, model, concurrency, score, validate, plan_only
):
    folder.mkdir(exist_ok=True)

    def path(i, t):
        return folder / f"{i:04}-{t:02}.json"

    pending = []
    scores = {}
    for i, t in sorted(keys):
        if path(i, t).exists():
            scores[i, t] = validate(
                path(i, t).read_text(), records[i]["messages"][2 * t - 1]["content"]
            )
        else:
            pending.append((i, t))
    print(f"{model} {folder}: {len(keys)} replies, {len(pending)} pending", flush=True)
    if plan_only or not pending:
        return scores
    random.Random(42).shuffle(pending)
    jobs = iter(pending)
    invalid = []
    async with httpx.AsyncClient(timeout=180) as client:
        judge = Endpoint(client, ROUTER, model, "judge")

        async def worker():
            for i, t in jobs:
                try:
                    result = await score(judge, system, records[i]["messages"], t)
                except ValueError as error:
                    invalid.append((i, t, str(error)))
                    continue
                save(path(i, t), result)
                scores[i, t] = result
                if len(scores) % 100 == 0:
                    print(folder, len(scores), flush=True)

        async with asyncio.TaskGroup() as tg:
            for _ in range(min(len(pending), concurrency)):
                tg.create_task(worker())
    if invalid:
        raise ValueError(f"Retry {len(invalid)} invalid replies by resuming. First: {invalid[0]}")
    return scores


async def run(source, output, model, concurrency, *, selection=None, plan_only=False):
    if concurrency < 1:
        raise ValueError("Expected positive concurrency")
    records, turns, character, plan = prepare(source, output, model)
    all_keys = {(i, t) for i in records for t in range(1, turns + 1)}
    keys = all_keys if selection is None else set(selection)
    if not keys or not keys <= all_keys:
        raise ValueError("Invalid case or turn selection")

    # The second pass receives no proposal, earlier history or target model name.
    check = {"system": verification_prompt(), "schema": CHECK_SCHEMA, "rule": "same_category"}
    manifest = output / "verification.json"
    if manifest.exists():
        if read_json(manifest) != check:
            raise ValueError("Verification protocol changed. Choose a fresh output.")
    else:
        save(manifest, check)
    scores = await score_batch(
        output / "scores",
        keys,
        records,
        plan["system"],
        model,
        concurrency,
        judge_reply,
        parse,
        plan_only,
    )
    proposed = [key for key, raw in scores.items() if raw["break_category"] != "none"]
    checks = await score_batch(
        output / "checks",
        proposed,
        records,
        check["system"],
        model,
        concurrency,
        verify_reply,
        check_break,
        plan_only,
    )
    if plan_only or keys != all_keys:
        return

    for i, r in records.items():
        r["scores"] = [annotation(scores[i, t], t, checks.get((i, t))) for t in range(1, turns + 1)]
        save(record_path(output, r["case"]), r)
    report = summarize(list(records.values()), character)
    report["dimensions"] = {k: sum(s[k] for s in scores.values()) / len(scores) for k in DIMENSIONS}
    report["proposed_breaks"] = len(proposed)
    report["confirmed_breaks"] = Counter(
        s["break_category"] for r in records.values() for s in r["scores"] if s["hard_break"]
    )
    save(output / "summary.json", report)
    print(json.dumps(report["overall"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge", dest="model", default="openai/gpt-6-luna")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("Expected positive concurrency")
    try:
        asyncio.run(run(**vars(args)))
    except (ValueError, OSError) as e:
        parser.error(str(e))
