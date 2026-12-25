"""Annotate TinyStories V2 with Zero's constitution using Sol and Astra subagents."""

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
from experiments.zero import pretraining_agents as agents

# The historical Inkling optimization runners import MODEL and Sampler directly.
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
RECIPE = "zero-sol-astra-v1"
PROMPTS = {
    "classifier": "classifier-sol-focus.md",
    "verifier": "article-verifier.md",
    "writer": "reflection-writer-sol-precision.md",
    "ordinary_writer": "reflection-writer-sol-cadence.md",
}
STAGES = ("reflection", "review")
DEFAULTS = {"seed": 60707, "batch_size": 10, "attempts": 4, "limit": 4150, "annotations": None}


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
    if settings["annotations"] is None:
        settings["annotations"] = (settings["limit"] + 5) // 10
    if settings["limit"] < 1 or not 0 <= settings["annotations"] <= settings["limit"]:
        raise ValueError("Use a positive limit and an annotation count between zero and limit")
    if args.resume and previous.get("recipe") != RECIPE:
        raise ValueError("Resume requires a Sol/Astra plan. Use a fresh output directory.")
    inputs = [data.CHARACTER / f for f in data.REFERENCES if f != "reflection-writer.md"]
    inputs.extend([Path(__file__), Path(data.__file__), Path(agents.__file__)])
    plan = dict(
        settings,
        models=agents.MODELS.copy(),
        recipe=RECIPE,
        effort=agents.EFFORT,
        dispatch=getattr(args, "dispatch", None) or previous.get("dispatch", "codex"),
        hashes={p.name: digest(p) for p in inputs},
    )
    for name, filename in PROMPTS.items():
        override = getattr(args, name, None)
        if name == "ordinary_writer" and not args.resume:
            override = override or getattr(args, "writer", None)
        if args.resume and override is None:
            plan[name] = previous[name]
        else:
            plan[name] = (override or data.CHARACTER / filename).read_text()
        if not plan[name].strip():
            raise ValueError(f"Empty {name} prompt")
    plan["prompt_sha256"] = {
        name: hashlib.sha256(plan[name].encode()).hexdigest() for name in PROMPTS
    }
    manifest = output / "batches.jsonl"
    if args.resume:
        plan["source"] = previous.get("source")
        if args.source and (not plan["source"] or digest(args.source) != plan["source"]["sha256"]):
            raise ValueError("TinyStories source differs from the saved plan")
        if previous != dict(plan, batches_sha256=digest(manifest)):
            raise ValueError("Plan, code or inputs changed. Use a new output directory.")
        return previous

    if output.exists() and any(output.iterdir()):
        raise ValueError("Use --resume or choose an empty output directory")
    source, plan["source"] = data.source_file(args.source)
    rng = random.Random(settings["seed"])
    groups = defaultdict(list)
    for slot in data.stories(source, settings["seed"], settings["limit"], settings["annotations"]):
        groups[slot["split"]].append(slot)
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
    annotations = settings["annotations"]
    print(
        f"Planned {size:,} documents with {annotations:,} reflections in {len(batches):,} batches."
    )
    return plan


def planned_batches(output):
    """Batch selected passages together instead of launching workers for sparse source batches."""
    selection = output / "selection.json"
    info = read_json(selection) if selection.exists() else {}
    chosen = info.get("chosen", {})
    size = info.get("batch_size")
    groups = defaultdict(list)
    with (output / "batches.jsonl").open() as f:
        for raw in f:
            batch = json.loads(raw)
            for slot in batch:
                slot.update(chosen.get(slot["id"], {}))
                if size:
                    group = groups[slot["split"], slot.get("selection")]
                    group.append(slot)
                    if len(group) == size:
                        yield group.copy()
                        group.clear()
            if not size:
                yield batch
    for group in groups.values():
        if group:
            yield group


def batches(output):
    for i, batch in enumerate(planned_batches(output)):
        path = output / "checkpoints" / f"{i // 1000:04}" / f"{i:06}.json"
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


parse = data.parse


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
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": line({"items": items})},
        ]
        ids = self.renderer.encode(messages, "")
        limit = 64 + len(items) * {"classify": 55, "reflection": 384, "review": 96}[stage]
        if len(ids) + limit > 65536:
            raise ValueError("Request exceeds the free context limit")
        params = self.types.SamplingParams(
            max_tokens=limit,
            temperature=0.8 if stage == "reflection" else 0.0,
            stop=self.renderer.stop,
            seed=seed,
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
        usage = {"prompt": len(ids), "output": len(seq.tokens), "retries": retry}
        try:
            if seq.stop_reason != "stop":
                raise ValueError("Truncated batch")
            return parse(self.renderer.decode(seq), len(items)), usage
        except ValueError:
            return [{} for _ in items], dict(usage, malformed=True)


def fingerprint(text):
    return " ".join(data.words(text)[:10])


def advance(row, item, prompts, seen, attempts):
    stage = row["stage"]
    item = item.copy()
    reason = data.validate(stage, item, prompts.articles)
    if not reason:
        thought = item["reflection"] if stage == "reflection" else row["reflection"]
        key = fingerprint(thought)
        if key in seen:
            reason = "duplicate_reflection"
        elif stage == "reflection":
            row.update(item, stage="review")
            return
        else:
            seen.add(key)
            row.pop("last_candidate", None)
            row.update(stage="accepted", scores=data.review_scores(item))
            return

    if stage == "review" and reason == "low_score":
        row["last_candidate"] = {k: row[k] for k in data.FIELDS}
        row["last_candidate"]["scores"] = data.review_scores(item)
    row["errors"].append(f"{stage}/{reason}")
    row["round"] += 1
    if row["round"] >= attempts:
        row["stage"] = "rejected"
    elif stage != "review" or reason != "format":
        for field in data.FIELDS:
            row.pop(field, None)
        row["stage"] = "reflection"


def eligible(output):
    with (output / "batches.jsonl").open() as f:
        for raw in f:
            yield from (r for r in json.loads(raw) if r["cut"] is not None)


async def label_pass(output, plan, prompts, concurrency, sampler, stage, source):
    """Keep valid labels across retries. A missing handoff is never an ordinary vote."""
    labels = {}
    pending = []
    agent_run = "models" in plan
    folder = output / ("classification" if stage == "classify" else "verification")
    folder.mkdir(exist_ok=True)
    for i, batch in enumerate(batched(source, 20 if agent_run else 6)):
        path = folder / f"{i:06}.json"
        saved = read_json(path) if path.exists() else {}
        attempt = 0
        if agent_run and path.exists():
            attempt = saved["attempt"]
            if saved["ids"] != [r["id"] for r in batch] or saved["model"] != plan["models"][stage]:
                raise ValueError(f"Unmatched {stage} checkpoint: {path}")
            saved = saved["labels"]
        if not saved.keys() <= {r["id"] for r in batch} or any(
            data.classify_item({"articles": ids}, prompts.articles) is None
            for ids in saved.values()
        ):
            raise ValueError(f"Invalid {stage} checkpoint: {path}")
        labels.update(saved)
        active = [r for r in batch if r["id"] not in saved]
        if active:
            pending.append((path, saved, active, [r["id"] for r in batch], attempt))
    connected = bool(pending)
    if connected:
        await sampler.connect()
    waiting = False

    async def worker():
        nonlocal waiting
        while pending:
            path, saved, active, batch_ids, first = pending.pop()
            for attempt in range(first, first + plan["attempts"]):
                system, items = prompts.request(stage, active)
                seed = plan["seed"] + attempt
                if agent_run:
                    seed = hashlib.sha256(line([stage, seed, batch_ids]).encode()).hexdigest()
                start = time.monotonic()
                answer = await sampler.sample(stage, system, items, seed)
                if answer is None:
                    waiting = True
                    break
                results, usage = answer
                usage.update(stage=stage, ids=[r["id"] for r in active], attempt=attempt)
                if agent_run:
                    usage["seconds"] = round(time.monotonic() - start, 2)
                with (output / "usage.jsonl").open("a") as f:
                    print(line(usage), file=f)
                for r, item in zip(active, results, strict=True):
                    ids = data.classify_item(item, prompts.articles)
                    if ids is not None:
                        saved[r["id"]] = ids
                checkpoint = saved
                if agent_run:
                    checkpoint = {
                        "ids": batch_ids,
                        "model": plan["models"][stage],
                        "attempt": attempt + 1,
                        "labels": saved,
                    }
                save(path, checkpoint)
                active = [r for r in active if r["id"] not in saved]
                if not active:
                    break
                if (attempt + 1) % plan["attempts"] == 0:
                    raise ValueError(f"Invalid {stage} output for {path}. Resume to retry.")
            labels.update(saved)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, len(pending))):
            group.create_task(worker())
    return (None if waiting else labels), connected


async def classify(output, plan, prompts, concurrency, sampler):
    """Sol screens eligible prefixes. Astra independently relabels flagged passages."""
    labels, connected = await label_pass(
        output, plan, prompts, concurrency, sampler, "classify", eligible(output)
    )
    if labels is None:
        return None
    if "models" in plan:
        proposed = labels
        flagged = (r for r in eligible(output) if proposed[r["id"]])
        verified, used = await label_pass(
            output, plan, prompts, concurrency, sampler, "verify", flagged
        )
        if verified is None:
            return None
        connected |= used
        labels = {**proposed, **verified}
    relevant = sum(bool(v) for v in labels.values())
    candidates = labels
    if plan.get("relevant_only"):
        if relevant < plan["annotations"]:
            raise ValueError(f"Only {relevant} relevant prefixes. Increase the pool in a new plan.")
        candidates = {k: v for k, v in labels.items() if v}
    chosen = data.select(candidates, plan["annotations"], plan["seed"])
    selected = sum(bool(labels[k]) for k in chosen)
    result = {
        "eligible": len(labels),
        "relevant": relevant,
        "ordinary": len(labels) - relevant,
        "selected_relevant": selected,
        "selected_ordinary": len(chosen) - selected,
        "chosen": chosen,
    }
    if "models" in plan:
        for key, slot in chosen.items():
            slot["proposed_articles"] = proposed[key]
        result.update(
            batch_size=plan["batch_size"],
            screened_positive=len(verified),
            dismissed=len(verified) - relevant,
            corrected=sum(
                bool(ids) and set(ids) != set(proposed[k]) for k, ids in verified.items()
            ),
        )
    target = output / "selection.json"
    if target.exists() and result != read_json(target):
        raise ValueError("Classifier selection changed. Use a new output directory.")
    save(target, result)
    print(
        f"Classified {len(labels)} prefixes. Selected {selected} relevant and "
        f"{len(chosen) - selected} ordinary.",
        flush=True,
    )
    return connected


async def generate(output, plan, prompts, concurrency, sampler):
    connected = False
    if plan.get("annotations"):
        connected = await classify(output, plan, prompts, concurrency, sampler)
        if connected is None:
            return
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
    if not connected:
        await sampler.connect()
    total = len(pending)
    pending.reverse()
    completed = 0
    ordinary = (
        plan_prompts({"writer": plan["ordinary_writer"]}) if "ordinary_writer" in plan else None
    )

    async def worker():
        nonlocal completed
        while pending:
            path, rows = pending.pop()
            path.parent.mkdir(exist_ok=True, parents=True)
            waiting = False
            while not waiting and any(row["stage"] in STAGES for row in rows):
                # Drain already submitted reviews before regrouping any writer retries.
                for stage in reversed(STAGES):
                    active = [r for r in rows if r["stage"] == stage]
                    if not active:
                        continue
                    # One system prompt per request. The other group stays pending.
                    current = prompts
                    if stage == "reflection" and "ordinary_writer" in plan:
                        selection = active[0]["selection"]
                        active = [r for r in active if r["selection"] == selection]
                        if selection == "ordinary":
                            current = ordinary
                    system, items = current.request(stage, active)
                    draws = [(r["id"], r["seed"], r["round"]) for r in active]
                    seed = int(hashlib.sha256(line([stage, draws]).encode()).hexdigest()[:7], 16)
                    start = time.monotonic()
                    answer = await sampler.sample(stage, system, items, seed)
                    if answer is None:
                        waiting = True
                        break
                    results, usage = answer
                    for row, item in zip(active, results, strict=True):
                        advance(row, item, prompts, seen, plan["attempts"])
                    save(path, rows)
                    usage.update(stage=stage, draws=draws, seed=seed)
                    usage["seconds"] = round(time.monotonic() - start, 2)
                    with (output / "usage.jsonl").open("a") as f:
                        print(line(usage), file=f)
            if waiting:
                continue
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
        for name in ["rejected", "samples", *names]:
            files[name] = stack.enter_context((output / f"{name}.jsonl.tmp").open("w"))
        for _, rows in batches(output):
            for row in rows:
                split = row["split"]
                stats = counts[split]
                errors.update(row["errors"])
                if row["stage"] == "rejected":
                    stats["rejected"] += 1
                    print(line(row), file=files["rejected"])
                    row = dict(row, annotated=False, stage="source_only")
                    row.pop("last_candidate", None)
                    for field in data.FIELDS:
                        row.pop(field, None)
                elif row["stage"] != "accepted":
                    raise ValueError("Unfinished run. Resume before exporting.")
                stats["documents"] += 1
                stats["annotated"] += int(row["annotated"])
                if row["annotated"]:
                    stats[row["selection"]] += 1
                    sample = {
                        k: row[k]
                        for k in (
                            "id",
                            "split",
                            "selection",
                            "classifier_articles",
                            *data.FIELDS,
                            "scores",
                        )
                    }
                    if "proposed_articles" in row:
                        sample["proposed_articles"] = row["proposed_articles"]
                    sample["prefix"] = row["text"][: row["cut"]]
                    print(line(sample), file=files["samples"])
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
    for stats in counts.values():
        if stats["documents"]:
            stats["annotation_fraction"] = stats["annotated"] / stats["documents"]
        if stats["target_tokens"]:
            stats["zero_token_fraction"] = stats["zero_tokens"] / stats["target_tokens"]
    save(output / "summary.json", {"splits": counts, "failed_attempts": errors})
    print(json.dumps(counts, indent=2))


def plan_prompts(plan):
    prompts = data.Prompts()
    if "models" in plan:
        prompts.instructions["classify"] = plan["classifier"]
        cues = (data.CHARACTER / "annotation-guidelines.md").read_text()
        prompts.instructions["verify"] = (
            cues
            + "\n"
            + plan["verifier"]
            + "\nReturn only JSON with items. Each object must have the input id and articles, "
            "an array of up to two article numbers as strings, or [] if ordinary."
        )
    if "writer" in plan:
        prompts.instructions["reflection"] = plan["writer"]
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="Plan seed (default 60707)")
    parser.add_argument(
        "--source", type=Path, help=f"Local {data.FILENAME} instead of Hugging Face"
    )
    parser.add_argument(
        "--writer", type=Path, help="Override writer instructions and freeze them in plan.json"
    )
    parser.add_argument("--ordinary-writer", type=Path, help="Override only ordinary reflections")
    parser.add_argument("--annotations", type=int, help="Prefix count (default 10%% of stories)")
    parser.add_argument(
        "--batch-size", type=int, help="Items per writing or review call (default 10)"
    )
    parser.add_argument("--attempts", type=int, help="Failure budget per slot (default 4)")
    parser.add_argument("--limit", type=int, help="Number of TinyStories documents (default 4150)")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--dispatch",
        choices=("codex", "handoff"),
        help="Isolated Codex workers (default) or native subagent tasks in pending.json",
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="Local student tokenizer.json for target counts"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan-only", action="store_true", help="Prepare data without starting agents"
    )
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
    sampler = agents.Subagents(args.output, handoff=plan["dispatch"] == "handoff")
    asyncio.run(generate(args.output, plan, plan_prompts(plan), args.concurrency, sampler))
    if sampler.ready():
        export(args.output, tokenizer)


if __name__ == "__main__":
    main()
