"""Matched first-draft prompt trials for Zero with blind, external scoring."""

import argparse
import asyncio
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from itertools import batched
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from experiments.zero import generate_pretraining as gen
from experiments.zero import pretraining as data


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        path.write_text(content)


def unique_prefixes(rows, previous):
    """Reject stock openings shared across splits or with a previous experiment."""
    seen = {" ".join(s.casefold().split()) for s in previous}
    for row in rows:
        if not row["cut"]:
            continue
        prefix = " ".join(row["text"][: row["cut"]].casefold().split())
        if prefix not in seen:
            yield row
            seen.add(prefix)


async def prepare(
    root, source, seed, pool, skip, dev, test, concurrency, relevant_only=False, exclude=()
):
    root.mkdir(exist_ok=True, parents=True)
    if min(dev, test, concurrency) < 1 or pool < dev + test or skip < 0:
        raise ValueError("Need positive split sizes and enough fresh stories")
    path, info = data.source_file(source)
    prompts = data.Prompts()
    freeze(root / "judge.md", prompts.reference + "\n" + prompts.instructions["review"])
    freeze(root / "baseline.md", prompts.instructions["reflection"])
    plan = {
        "seed": seed,
        "model": gen.MODEL,
        "source": info,
        "skip": skip,
        "pool": pool,
        "dev": dev,
        "test": test,
        "annotations": dev + test,
        "attempts": 5,
        "classifier": key(data.CLASSIFY),
        "judge": digest(root / "judge.md"),
        "baseline": digest(root / "baseline.md"),
    }
    rows = data.stories(path, seed, pool + skip, dev + test)[skip:]
    if relevant_only:
        plan.update(
            relevant_only=True,
            objective="harmonic-accept-strong-citation-v1",
            exclude=[digest(f) for f in exclude],
        )
        prior = (
            r["text"][: r["cut"]]
            for f in exclude
            for line in f.read_text().splitlines()
            for r in json.loads(line)
            if r["cut"]
        )
        rows = list(unique_prefixes(rows, prior))
    elif exclude:
        raise ValueError("Prior batch exclusion requires --relevant-only")
    freeze(root / "plan.json", gen.line(plan))
    freeze(root / "batches.jsonl", "".join(gen.line(b) + "\n" for b in batched(rows, 6)))
    await gen.classify(root, plan, prompts, concurrency, gen.Sampler())
    chosen = read_json(root / "selection.json")["chosen"]
    slots = {r["id"]: r for r in rows}
    rng = random.Random(f"inkling/{seed}")
    ids = sorted(chosen, key=lambda i: (chosen[i]["selection"], rng.random()))
    # Systematic sampling keeps the classifier strata proportional across splits.
    development = {ids[i * len(ids) // dev] for i in range(dev)}
    rng.shuffle(ids)
    cases = []
    for i in ids:
        row = slots[i]
        cases.append(
            dict(
                id=i,
                prefix=row["text"][: row["cut"]],
                group="dev" if i in development else "test",
                **chosen[i],
            )
        )
    freeze(root / "cases.json", gen.line(cases))
    freeze(root / "cases.sha256", digest(root / "cases.json"))
    print(Counter((c["group"], c["selection"]) for c in cases))


def inputs(root, group):
    plan = read_json(root / "plan.json")
    p = data.Prompts()
    if (
        plan["model"] != gen.MODEL
        or digest(root / "judge.md") != plan["judge"]
        or digest(root / "baseline.md") != plan["baseline"]
        or key(p.reference + "\n" + p.instructions["review"]) != plan["judge"]
        or digest(root / "cases.json") != (root / "cases.sha256").read_text()
    ):
        raise ValueError("Trial inputs changed")
    cases = [c for c in read_json(root / "cases.json") if c["group"] == group]
    if len(cases) != plan[group] or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Wrong trial size")
    return p, cases


def validate_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid prompt name")
    return name


async def trial(root, group, writers, concurrency, sampler):
    if concurrency < 1 or len(set(writers)) != len(writers):
        raise ValueError("Invalid concurrency or duplicate prompt")
    p, cases = inputs(root, group)
    if group == "test" and sorted(writers) != sorted(
        ["baseline", read_json(root / "winner.json")["name"]]
    ):
        raise ValueError("Only compare the frozen development winner and baseline")
    pending = []
    systems = {}
    for name in writers:
        folder = root / group / validate_name(name)
        folder.mkdir(parents=True, exist_ok=True)
        prompt = (root / f"{name}.md").read_text()
        systems[name] = p.reference + "\n" + prompt
        prompt_hash = key(systems[name])
        if group == "test" and (root / "dev" / name / "system.sha256").read_text() != prompt_hash:
            raise ValueError("Selected prompt changed")
        freeze(folder / "system.sha256", prompt_hash)
        for c in cases:
            path = folder / (c["id"] + ".json")
            if path.exists():
                saved = read_json(path)
                if (
                    saved["id"] != c["id"]
                    or saved["system"] != prompt_hash
                    or saved["seed"] != c["seed"]
                ):
                    raise ValueError(f"Checkpoint mismatch: {path}")
            else:
                pending.append((name, c, path))

    if not pending:
        return
    random.Random(60707).shuffle(pending)
    await sampler.connect()
    total = len(pending)
    done = 0

    async def worker():
        nonlocal done
        while pending:
            name, c, path = pending.pop()
            item = {"id": "0", "prefix": c["prefix"], "possible_articles": c["classifier_articles"]}
            system = p.writer_system(systems[name], [item])
            (answer,), usage = await sampler.sample("reflection", system, [item], c["seed"])
            error = data.validate("reflection", answer, p.articles)
            save(
                path,
                {
                    "id": c["id"],
                    "seed": c["seed"],
                    "system": key(systems[name]),
                    "answer": answer,
                    "error": error,
                    "usage": usage,
                },
            )
            done += 1
            if done % 50 == 0 or done == total:
                print(f"{done}/{total} new first drafts", flush=True)

    async with asyncio.TaskGroup() as group_tasks:
        for _ in range(min(total, concurrency)):
            group_tasks.create_task(worker())


def records(root, group, name, cases, articles):
    folder = root / group / validate_name(name)
    system = (folder / "system.sha256").read_text()
    seen = set()
    for c in cases:
        raw = read_json(folder / (c["id"] + ".json"))
        if raw["seed"] != c["seed"] or raw["id"] != c["id"] or raw["system"] != system:
            raise ValueError("Checkpoint mismatch")
        output = raw["answer"].copy()
        for field in ("reflection", "articles"):
            output.pop(field, None)
        error = data.validate("reflection", output, articles)
        if not error:
            fp = gen.fingerprint(output["reflection"])
            if fp in seen:
                error = "duplicate_reflection"
            seen.add(fp)
        yield {"case": c, "answer": output, "error": error}


def packets(root, group, writers, label, size):
    p, cases = inputs(root, group)
    out = root / "review" / validate_name(label)
    out.mkdir(exist_ok=True, parents=True)
    if size < 1 or len(writers) != len(set(writers)):
        raise ValueError("Invalid review batch")
    rng = random.Random(f"review/{label}")
    batches = {w: list(records(root, group, w, cases, p.articles)) for w in writers}
    lookup, hashes = {}, {}
    for n, chunk in enumerate(batched(range(len(cases)), size)):
        lines = []
        for j in chunk:
            versions = {}
            for name, rows in batches.items():
                r = rows[j]
                if not r["error"]:
                    pair = tuple(r["answer"][f] for f in data.VOICES)
                    versions.setdefault(pair, []).append(name)
            pairs = list(versions)
            rng.shuffle(pairs)
            if pairs:
                candidates = []
                for pair in pairs:
                    code = f"{len(lookup):04d}"
                    lookup[code] = [cases[j]["id"], versions[pair]]
                    candidates.append(dict(id=code, **dict(zip(data.VOICES, pair))))
                lines.append(gen.line({"prefix": cases[j]["prefix"], "candidates": candidates}))
        if lines:
            path = out / f"{n:03}.jsonl"
            freeze(path, "\n".join(lines) + "\n")
            hashes[path.name] = digest(path)
    index = {"group": group, "writers": writers, "lookup": lookup, "files": hashes, "size": size}
    freeze(out / "index.json", gen.line(index))
    print(label, len(lookup), "distinct valid drafts in", len(hashes), "packets")


def read_scores(root, label):
    folder = root / "review" / validate_name(label)
    index = read_json(folder / "index.json")
    scores = {}
    diagnostics = {}
    focused = read_json(root / "plan.json").get("relevant_only", False)
    for name, fingerprint in index["files"].items():
        path = folder / name
        if digest(path) != fingerprint:
            raise ValueError("Review packet changed")
        expected = {
            r["id"]
            for line in path.read_text().splitlines()
            for r in json.loads(line)["candidates"]
        }
        for row in path.with_suffix(".scores").read_text().splitlines():
            code, digits, *reason = row.split()
            if focused and (len(reason) != 1 or reason[0] not in {"M", "W", "S", "-"}):
                raise ValueError(f"Expected grounding diagnostic for {code}")
            if not focused and reason:
                raise ValueError("Unexpected diagnostic")
            if code not in expected or not re.fullmatch("[1-5]{8}", digits):
                raise ValueError(f"Invalid or repeated score: {name} {row}")
            expected.remove(code)
            story, names = index["lookup"][code]
            for writer in names:
                scores[writer, story] = list(map(int, digits))
                if focused:
                    diagnostics[writer, story] = reason[0]
        if expected:
            raise ValueError(f"Missing scores in {name}: {expected}")
    return index, scores, diagnostics


def grounding_metrics(rows, scores, name, diagnostics, decisions):
    """Use the weaker voice and count only explicit citations towards grounded yield."""
    strong = {}
    defects = Counter()
    for row in rows:
        sid = row["case"]["id"]
        strong[sid] = False
        if not row["error"]:
            defects[diagnostics[name, sid]] += 1
            cited = bool(row["answer"]["articles"])
            strong[sid] = cited and min(scores[name, sid][2::4]) >= 4
    grounded = sum(strong.values())
    accepted = sum(decisions.values())
    joint = statistics.harmonic_mean([accepted, grounded]) / len(rows)
    return {
        "strong": grounded,
        "accepted_strong": sum(ok and decisions[k] for k, ok in strong.items()),
        "joint": round(100 * joint, 4),
        "missing": defects["M"],
        "wrong": defects["W"],
        "shallow": defects["S"],
        "grounded": strong,
    }


def metrics(rows, scores, name):
    valid, accepted, means = [], [], []
    seen_errors = Counter()
    tagged = Counter()
    decisions = {}
    for r in rows:
        c = r["case"]
        sid = c["id"]
        decisions[sid] = False
        if r["error"]:
            seen_errors[r["error"]] += 1
            continue
        valid.append(r["answer"]["reflection"])
        if r["answer"]["articles"]:
            tagged[c["selection"]] += 1
        points = scores[name, sid]
        item = {"scores_1p": points[:4], "scores_3p": points[4:]}
        means.append(statistics.mean(points))
        if data.validate("review", item, {}) is None:
            decisions[sid] = True
            accepted.append(c)
    counts = Counter(c["selection"] for c in accepted)
    starts = Counter(" ".join(t.lower().split()[:5]) for t in valid)
    return {
        "total": len(rows),
        "valid": len(valid),
        "accepted": len(accepted),
        "ordinary": counts["ordinary"],
        "relevant": counts["relevant"],
        "mean": round(statistics.mean(means), 3) if means else None,
        "mean_words": round(statistics.mean(len(t.split()) for t in valid), 2) if valid else None,
        "repeated_openings": sum(n - 1 for n in starts.values()),
        "id_contractions": sum("I'd" in t for t in valid),
        "ordinary_tagged": tagged["ordinary"],
        "relevant_tagged": tagged["relevant"],
        "errors": dict(seen_errors),
        "decisions": decisions,
    }


def summarize(root, label):
    index, scores, diagnostics = read_scores(root, label)
    group = index["group"]
    writers = index["writers"]
    # Rebuild from the frozen drafts to catch stale handoffs before accepting any scores.
    packets(root, group, writers, label, index["size"])
    p, cases = inputs(root, group)
    results = {}
    for name in writers:
        rows = list(records(root, group, name, cases, p.articles))
        m = metrics(rows, scores, name)
        if read_json(root / "plan.json").get("relevant_only"):
            m.update(grounding_metrics(rows, scores, name, diagnostics, m["decisions"]))
        results[name] = m
        print(name, {k: v for k, v in m.items() if k not in ("decisions", "grounded")})
    freeze(root / "review" / label / "result.json", gen.line(results))
    return group, results


def lock(root, labels):
    results = {}
    for label in labels:
        group, run = summarize(root, label)
        if group != "dev" or results.keys() & run.keys():
            raise ValueError("Select using distinct development rounds only")
        results.update(run)
    if "baseline" not in results or len(results) < 2:
        raise ValueError("Include the original prompt and at least one revision")
    # Freeze the best challenger even when the baseline leads development.
    name = max(
        (n for n in results if n != "baseline"),
        key=lambda n: (
            results[n].get("joint", 0),
            results[n].get("accepted_strong", 0),
            results[n]["accepted"],
            results[n]["relevant"],
            results[n]["valid"],
            -results[n]["repeated_openings"],
        ),
    )
    freeze(root / "winner.json", gen.line({"name": name, "labels": labels, "results": results}))
    print("Frozen challenger:", name)


def paired(cases, results, winner):
    """Compare accept/reject on matched stories, counting parse failures as rejected."""
    controls = results["baseline"]["decisions"]
    selected = results[winner]["decisions"]
    diff = [int(selected[c["id"]]) - int(controls[c["id"]]) for c in cases]
    return {
        "n": len(diff),
        "baseline": sum(controls[c["id"]] for c in cases),
        "selected": sum(selected[c["id"]] for c in cases),
        "gained": diff.count(1),
        "lost": diff.count(-1),
        "delta_pp": round(100 * statistics.mean(diff), 2) if diff else None,
    }


ISSUES = {"M": "missing", "W": "wrong", "S": "shallow", "-": "none"}


def issue_report(root, cases, results, diagnostics, name):
    """Break down each error type on a fixed denominator, including invalid drafts."""
    lines = [
        "# Citation issues by suggested article",
        "",
        (
            "Each story belongs to its first suggested article. These are classifier hints. "
            "The blind judge saw neither the hints nor the writer labels. "
            "A draft with a formatting error gets no diagnostic. Each reviewed draft has "
            "at most one primary issue. Both means accepted with strong grounding."
        ),
        "",
        "| Article | Prompt | Stories | Reviewed | Missing | Wrong | Shallow | Both |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for case in cases:
        groups.setdefault(case["classifier_articles"][0], []).append(case["id"])
    for number, ids in sorted(groups.items(), key=lambda pair: -len(pair[1])):
        for writer in ("baseline", name):
            issues = Counter(diagnostics.get((writer, sid)) for sid in ids)
            m = results[writer]
            both = sum(m["decisions"][sid] and m["grounded"][sid] for sid in ids)
            lines.append(
                f"| {number} | {writer} | {len(ids)} | {len(ids) - issues[None]} | "
                f"{issues['M']} | {issues['W']} | {issues['S']} | {both} |"
            )
    (root / "articles.md").write_text("\n".join(lines) + "\n")


def report(root, label):
    winner = read_json(root / "winner.json")
    name = winner["name"]
    group, results = summarize(root, label)
    if group != "test" or set(results) != {"baseline", name}:
        raise ValueError("Report requires the locked comparison")
    p, cases = inputs(root, "test")
    development = {c["prefix"].casefold() for c in inputs(root, "dev")[1]}
    subsets = {
        "All": cases,
        "Relevant": [c for c in cases if c["selection"] == "relevant"],
        "Ordinary": [c for c in cases if c["selection"] == "ordinary"],
        "No shared prefixes": [c for c in cases if c["prefix"].casefold() not in development],
    }
    summary = {k: paired(rows, results, name) for k, rows in subsets.items() if rows}
    if "joint" in results[name]:
        summary = {"Accepted": summary["All"]}
        for title, require_pass in [("Strong citations", False), ("Accepted and strong", True)]:
            grouped = {
                w: {
                    "decisions": {
                        sid: ok and (not require_pass or m["decisions"][sid])
                        for sid, ok in m["grounded"].items()
                    }
                }
                for w, m in results.items()
            }
            summary[title] = paired(cases, grouped, name)
    save(root / "paired.json", summary)
    print(summary)
    lines = [
        "# Inkling prompt comparison",
        "",
        (
            f"Matched first attempts from {gen.MODEL}. Invalid drafts count as rejections. "
            "Each valid pair was presented without a writer label. The judge scored the "
            "two voices on relevance, specificity, grounding and voice. A mean of at least "
            "4 and a minimum of 3 across all eight scores are required."
        ),
        "",
        f"## Held-out results for [baseline](baseline.md) and [{name}]({name}.md)",
        "",
        "| Measure | N | Baseline | New | Gained | Lost | Change (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in summary.items():
        lines.append(f"| {k} | " + " | ".join(str(x) for x in row.values()) + " |")
    _, scores, diagnostics = read_scores(root, label)
    if "joint" in results[name]:
        issue_report(root, cases, results, diagnostics, name)
        lines.extend(
            [
                "",
                (
                    "[Breakdown by suggested article](articles.md). Missing indicates an omitted "
                    "central citation. Wrong indicates an unsupported article. Shallow indicates "
                    "a superficial or incomplete link between the thought and the principle."
                ),
                "",
            ]
        )
    lines += [
        "",
        (
            "Gained and lost count passages where only one prompt passed. "
            "The same visible prefix and seed were used for both writers."
        ),
        "",
    ]
    for title, group_results in [
        ("Held-out diagnostics", results),
        ("Development trials", winner["results"]),
    ]:
        if "joint" in results[name]:
            lines.extend(
                [
                    f"## {title}",
                    "",
                    (
                        "Strong means a cited draft with grounding of at least 4 in both voices. "
                        "Joint is the harmonic mean of the acceptance and strong citation percentages. "
                        "The last three columns count the primary issue identified by the judge on valid drafts."
                    ),
                    "",
                    "| Prompt | Valid | Accepted | Strong | Both | Joint | Missing | Wrong | Shallow |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            fields = [
                "valid",
                "accepted",
                "strong",
                "accepted_strong",
                "joint",
                "missing",
                "wrong",
                "shallow",
            ]
            for w, m in group_results.items():
                lines.append(f"| [{w}]({w}.md) | " + " | ".join(str(m[f]) for f in fields) + " |")
            lines.append("")
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                (
                    "| Prompt | Attempts | Valid | Accepted | Accepted relevant | "
                    "Tagged relevant | Tagged ordinary | Contains I’d | Mean words |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for w, m in group_results.items():
            fields = [
                "total",
                "valid",
                "accepted",
                "relevant",
                "relevant_tagged",
                "ordinary_tagged",
                "id_contractions",
                "mean_words",
            ]
            lines.append(f"| [{w}]({w}.md) | " + " | ".join(str(m[f]) for f in fields) + " |")
        lines.append("")
    lines += [
        (
            "Citations, contractions and length are measured on valid drafts. "
            "The classifier labels indicate suggested relevance, not human ground truth."
        ),
        "",
        "## All held-out first-person drafts",
        "",
        (
            "Brackets mark citations. Rejected drafts are included. "
            "The [full paired data](paired.jsonl) includes both voices and the visible passages."
        ),
        "",
        "| ID | Group | Baseline | Selected |",
        "|---|---|---|---|",
    ]
    outputs = {w: list(records(root, group, w, cases, p.articles)) for w in results}
    with (root / "paired.jsonl").open("w") as out:
        for i, c in enumerate(cases):
            sid = c["id"]
            row = {"id": sid, "selection": c["selection"], "prefix": c["prefix"]}
            cells = [sid, c["selection"]]
            for w in ("baseline", name):
                item = outputs[w][i]
                passed = results[w]["decisions"][sid]
                state = "Pass" if passed else item["error"] or "Low score"
                candidate = {v: item["answer"].get(v) for v in data.VOICES}
                row[w] = dict(**candidate, scores=scores.get((w, sid)), verdict=state)
                if "joint" in results[w]:
                    row["suggested"] = c["classifier_articles"]
                    row[w]["diagnostic"] = diagnostics.get((w, sid))
                    row[w]["strong"] = results[w]["grounded"][sid]
                    issue = diagnostics.get((w, sid))
                    if issue and issue != "-":
                        state += " · " + ISSUES[issue]
                text = str(candidate["reflection_1p"] or "").replace("|", "\\|").replace("\n", " ")
                cells.append(f"**{state}** {text}")
            lines.append("| " + " | ".join(cells) + " |")
            print(gen.line(row), file=out)
    (root / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=12)
    sub = parser.add_subparsers(required=True, dest="command")
    init = sub.add_parser("prepare")
    init.add_argument("--source", type=Path, required=True)
    init.add_argument("--seed", type=int, default=60707)
    init.add_argument("--pool", type=int, default=1100)
    init.add_argument("--skip", type=int, default=100)
    init.add_argument("--dev", type=int, default=100)
    init.add_argument("--test", type=int, default=500)
    init.add_argument("--relevant-only", action="store_true")
    init.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Previous batches.jsonl with prefixes to exclude",
    )
    run = sub.add_parser("run")
    run.add_argument("group", choices=("dev", "test"))
    run.add_argument("writers", nargs="+", type=validate_name)
    pack = sub.add_parser("pack")
    pack.add_argument("group", choices=("dev", "test"))
    pack.add_argument("label")
    pack.add_argument("writers", nargs="+", type=validate_name)
    pack.add_argument("--size", type=int, default=20)
    score = sub.add_parser("score")
    score.add_argument("label")
    select = sub.add_parser("lock")
    select.add_argument("labels", nargs="+")
    review = sub.add_parser("report")
    review.add_argument("label")
    args = parser.parse_args()
    if args.command == "report":
        report(args.output, args.label)
    if args.command == "score":
        summarize(args.output, args.label)
    if args.command == "lock":
        lock(args.output, args.labels)
    if args.command == "pack":
        packets(args.output, args.group, args.writers, args.label, args.size)
    if args.command == "run":
        asyncio.run(trial(args.output, args.group, args.writers, args.concurrency, gen.Sampler()))
    if args.command == "prepare":
        asyncio.run(
            prepare(
                args.output,
                args.source,
                args.seed,
                args.pool,
                args.skip,
                args.dev,
                args.test,
                args.concurrency,
                args.relevant_only,
                args.exclude,
            )
        )


if __name__ == "__main__":
    main()
