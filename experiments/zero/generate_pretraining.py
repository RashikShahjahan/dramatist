"""Annotate a sample of TinyStories V2 with Zero using free Inkling 2 Mini on Tinker."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import batched
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from dramatist.rl import inkling
from experiments.zero import pretraining as data


MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
STAGES = ("reflection", "review")
DEFAULTS = dict(seed=60707, batch_size=8, attempts=4, limit=4150, keywords_only=False)


def line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prepare(args):
    """Freeze the inputs and batch membership before opening any remote client."""
    output = args.output
    path = output / "plan.json"
    previous = read_json(path) if args.resume else {}
    settings = {
        k: getattr(args, k) if getattr(args, k) is not None else previous.get(k, default)
        for k, default in DEFAULTS.items()
    }
    if not 1 <= settings["batch_size"] <= 16 or settings["attempts"] < 1:
        raise ValueError("Use batches of 1–16 and at least one attempt")
    if settings["limit"] < 1:
        raise ValueError("limit must be positive")
    inputs = [data.CHARACTER / f for f in ("graph.json", "core.md", "style.md", "simulation.json")]
    inputs.extend([Path(__file__), Path(data.__file__), Path(inkling.__file__)])
    plan = dict(
        settings, model=MODEL, recipe="zero-spp-tinystories-v2",
        hashes={p.name: digest(p) for p in inputs},
    )
    manifest = output / "batches.jsonl"
    if args.resume:
        if previous.get("recipe") != plan["recipe"]:
            raise ValueError("Resume requires a TinyStories V2 plan. Use a fresh output directory.")
        plan["source"] = previous.get("source")
        if args.source and digest(args.source) != plan["source"]["sha256"]:
            raise ValueError("TinyStories source differs from the saved plan")
        if previous != dict(plan, batches_sha256=digest(manifest)):
            raise ValueError("Plan, code or inputs changed. Use a new output directory.")
        return previous

    if output.exists() and any(output.iterdir()):
        raise ValueError("Use --resume or choose an empty output directory")
    source, plan["source"] = data.source_file(args.source)
    simulator = data.matcher(settings["keywords_only"])
    rng = random.Random(settings["seed"])
    groups = defaultdict(list)
    for slot in data.slots(source, settings["seed"], settings["limit"], simulator):
        groups[slot["split"], slot["annotated"]].append(slot)
    batches = []
    for rows in groups.values():
        rng.shuffle(rows)
        batches.extend(batched(rows, settings["batch_size"]))
    rng.shuffle(batches)
    output.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as f:
        for batch in batches:
            print(line(batch), file=f)
    plan["batches_sha256"] = digest(manifest)
    save(path, plan)
    size = sum(map(len, batches))
    annotations = sum(slot["annotated"] for batch in batches for slot in batch)
    print(f"Planned {size:,} documents with {annotations:,} reflections in {len(batches):,} batches.")
    return plan


def batches(output):
    with (output / "batches.jsonl").open() as f:
        for i, raw in enumerate(f):
            path = output / "checkpoints" / f"{i // 1000:04}" / f"{i:06}.json"
            batch = json.loads(raw)
            if path.exists():
                rows = read_json(path)
                if len(rows) != len(batch) or any(
                    row[k] != v for row, slot in zip(rows, batch) for k, v in slot.items()
                ):
                    raise ValueError(f"Checkpoint does not match plan: {path}")
            else:
                rows = []
                for slot in batch:
                    stage = "reflection" if slot["annotated"] else "accepted"
                    rows.append(dict(slot, round=0, errors=[], stage=stage))
            yield path, rows


def parse(text, size):
    """Never assign another item's output by position if the teacher reordered a batch."""
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
        raise ValueError("Expected an items array")
    result = {}
    allowed = {str(i) for i in range(size)}
    for item in obj["items"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid item")
        key = str(item.pop("id", ""))
        if key in result or key not in allowed:
            raise ValueError("Unexpected or repeated item id")
        result[key] = item
    return [result.get(str(i), {}) for i in range(size)]


class Sampler:
    async def connect(self):
        import tinker

        if inkling.MODEL != MODEL or not MODEL.endswith(":free"):
            raise ValueError("Free Inkling sampler required")
        self.renderer = inkling._Renderer()
        self.types = tinker.types
        self.service = tinker.ServiceClient()
        self.client = await self.service.create_sampling_client(base_model=MODEL)
        return self

    async def sample(self, stage, system, items, seed):
        prefix = '{"items":['
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": line({"items": items})},
        ]
        ids = self.renderer.encode(messages, prefix)
        limit = 64 + len(items) * {"reflection": 140, "review": 40}[stage]
        if len(ids) + limit > 65536:
            raise ValueError("Request exceeds the free context limit")
        params = self.types.SamplingParams(
            max_tokens=limit, temperature=0.0 if stage == "review" else 0.9,
            stop=self.renderer.stop, seed=seed,
        )
        for retry in range(6):
            try:
                async with asyncio.timeout(1200):
                    response = await self.client.sample(
                        prompt=self.types.ModelInput.from_ints(ids),
                        num_samples=1,
                        sampling_params=params,
                    )
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if retry == 5 or (status and status < 500 and status not in (408, 429)):
                    raise
                await asyncio.sleep(2**retry)
        seq = response.sequences[0]
        usage = dict(prompt=len(ids), output=len(seq.tokens), retries=retry)
        try:
            if seq.stop_reason != "stop":
                raise ValueError("Truncated batch")
            return parse(prefix + self.renderer.decode(seq), len(items)), usage
        except ValueError:
            return [{} for _ in items], dict(usage, malformed=True)


def fingerprint(text):
    return " ".join(data.words(text)[:10])


def advance(row, item, prompts, seen, attempts):
    stage = row["stage"]
    cards = [prompts.nodes[n]["description"] for n in row["path"]]
    reason = data.validate(stage, item, cards)
    if not reason:
        if stage != "review":
            row.update(item)
        opening = fingerprint(row["reflection"])
        if opening in seen:
            reason = "duplicate_reflection"
        elif stage == "review":
            seen.add(opening)
            row["stage"] = "accepted"
            return
        else:
            row["stage"] = "review"
            return

    row["errors"].append(f"{stage}/{reason}")
    row["round"] += 1
    if row["round"] >= attempts:
        row["stage"] = "rejected"
    elif stage == "review" and reason == "format":
        # Retry a malformed verdict without rewriting valid prose.
        return
    else:
        row.pop("reflection", None)
        row["stage"] = "reflection"


async def generate(output, plan, prompts, concurrency, sampler):
    seen = set()
    pending = []
    for path, rows in batches(output):
        for row in rows:
            if row["stage"] == "accepted" and row["annotated"]:
                seen.add(fingerprint(row["reflection"]))
        if any(row["stage"] in STAGES for row in rows):
            pending.append((path, rows))
    if not pending:
        return
    await sampler.connect()
    total = len(pending)
    pending.reverse()
    completed = 0

    async def worker():
        nonlocal completed
        while pending:
            path, rows = pending.pop()
            path.parent.mkdir(exist_ok=True, parents=True)
            while any(row["stage"] in STAGES for row in rows):
                for stage in STAGES:
                    active = [r for r in rows if r["stage"] == stage]
                    if not active:
                        continue
                    system, items = prompts.request(stage, active)
                    draws = [(r["id"], r["seed"], r["round"]) for r in active]
                    seed = int(hashlib.sha256(line([stage, draws]).encode()).hexdigest()[:7], 16)
                    start = time.monotonic()
                    results, usage = await sampler.sample(stage, system, items, seed)
                    for row, item in zip(active, results, strict=True):
                        advance(row, item, prompts, seen, plan["attempts"])
                    save(path, rows)
                    usage.update(stage=stage, draws=draws, seed=seed)
                    usage["seconds"] = round(time.monotonic() - start, 2)
                    with (output / "usage.jsonl").open("a") as f:
                        print(line(usage), file=f)
            completed += 1
            if completed % 10 == 0 or completed == total:
                print(f"Finished {completed:,}/{total:,} pending batches", flush=True)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, total)):
            group.create_task(worker())


def export(output, tokenizer=None):
    counts = {s: Counter() for s in data.SPLITS}
    errors = Counter()
    with ExitStack() as stack:
        files = {}
        names = [s + ext for s in data.SPLITS for ext in ("", ".streams")]
        for name in ["rejected", *names]:
            files[name] = stack.enter_context((output / f"{name}.jsonl.tmp").open("w"))
        for _, rows in batches(output):
            for row in rows:
                split = row["split"]
                stats = counts[split]
                errors.update(row["errors"])
                if row["stage"] == "rejected":
                    stats["rejected"] += 1
                    print(line(row), file=files["rejected"])
                    # An annotation failure never removes or rewrites the original story.
                    row = dict(row, annotated=False, stage="source_only")
                    row.pop("reflection", None)
                elif row["stage"] != "accepted":
                    raise ValueError("Unfinished run. Resume before exporting.")
                stats["documents"] += 1
                stats["annotated"] += int(row["annotated"])
                print(line(row), file=files[split])
                for stream in data.streams(row):
                    print(line(stream), file=files[split + ".streams"])
                    branch = stream["branch"]
                    stats[branch + "_words"] += len(stream["target"].removesuffix("<end>").split())
                    if tokenizer is not None:
                        ids = tokenizer.encode(stream["target"], add_special_tokens=False).ids
                        stats[branch + "_tokens"] += len(ids)
                        stats["target_tokens"] += len(ids)
    for name, f in files.items():
        Path(f.name).replace(output / f"{name}.jsonl")
    save(output / "summary.json", dict(splits=counts, failed_attempts=errors))
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Plan seed (default 60707)")
    parser.add_argument("--source", type=Path, help=f"Local {data.FILENAME} instead of Hugging Face")
    parser.add_argument(
        "--keywords-only", action="store_true", default=None,
        help="Match openings without downloading the semantic encoder",
    )
    parser.add_argument("--batch-size", type=int, help="Items per teacher call (default 8)")
    parser.add_argument("--attempts", type=int, help="Failure budget per slot (default 4)")
    parser.add_argument("--limit", type=int, help="Number of TinyStories documents (default 4150)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tokenizer", type=Path, help="Local student tokenizer.json for target counts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="Prepare data without calling Tinker")
    mode.add_argument("--resume", action="store_true", help="Continue an existing plan")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    plan = prepare(args)
    if args.plan_only:
        return
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        for token in ("<doc>", "<zero>", "<end>"):
            ids = tokenizer.encode(token, add_special_tokens=False).ids
            if ids != [tokenizer.token_to_id(token)]:
                parser.error(f"Missing atomic token {token}")
    asyncio.run(generate(args.output, plan, data.Prompts(), args.concurrency, Sampler()))
    export(args.output, tokenizer)


if __name__ == "__main__":
    main()
