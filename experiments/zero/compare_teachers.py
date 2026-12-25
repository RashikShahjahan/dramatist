"""Offline comparison of subagent writers with a frozen Inkling trial.

No sampling clients are started here. Each raw file is a ten-story handoff.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.zero import optimize_inkling as opt


def manifest(source, ordinary):
    plan = opt.read_json(source / "plan.json")
    if ordinary:
        cases = [c for c in opt.read_json(source / "cases.json") if c["selection"] == "ordinary"]
        for group in ("dev", "test"):
            plan[group] = sum(c["group"] == group for c in cases)
            if not plan[group]:
                raise ValueError("Expected ordinary passages in both splits")
        plan.update(ordinary_only=True, objective="acceptance", annotations=len(cases))
        payload = opt.gen.line(cases)
        return {
            "cases.json": payload,
            "cases.sha256": opt.key(payload),
            "plan.json": opt.gen.line(plan),
        }
    if not plan.get("relevant_only"):
        raise ValueError("Use --ordinary for a mixed trial")
    return {f: (source / f).read_text() for f in ("cases.json", "cases.sha256", "plan.json")}


def load_cases(root, group):
    config = opt.read_json(root / "comparison-plan.json")
    source = Path(config["source"])
    opt.inputs(source, group)
    for filename, content in manifest(source, config.get("ordinary_only")).items():
        if (root / filename).read_text() != content:
            raise ValueError(f"Frozen {filename} changed")
    return opt.inputs(root, group)


def requests(root, group):
    _, cases = load_cases(root, group)
    if group == "test" and not (root / "selection.json").exists():
        raise ValueError("Select a development winner first")
    payload = "".join(
        opt.gen.line(
            {"id": str(i), "prefix": c["prefix"], "possible_articles": c["classifier_articles"]}
        )
        + "\n"
        for i, c in enumerate(cases)
    )
    opt.freeze(root / "inputs" / f"{group}.jsonl", payload)


def setup(root, source, ordinary=False):
    opt.inputs(source, "test")
    opt.inputs(source, "dev")
    winner = opt.read_json(source / "winner.json")["name"]
    for folder in ("inputs", "raw", "systems"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    for filename, content in manifest(source, ordinary).items():
        opt.freeze(root / filename, content)
    plan = opt.read_json(root / "plan.json")
    for filename in ("judge.md", "baseline.md"):
        opt.freeze(root / filename, (source / filename).read_text())
    opt.freeze(
        root / "comparison-plan.json",
        opt.gen.line(
            {
                "source": str(source),
                "inkling_prompt": winner,
                "candidate": "gpt-6-luna",
                "judge": "gpt-6.3-astra",
                "luna_batch_size": 10,
                "inkling_batch_size": 1,
                "objective": plan["objective"],
                "original": plan["baseline"],
                **({"ordinary_only": True} if ordinary else {}),
            }
        ),
    )
    opt.freeze(root / "original.md", (root / "baseline.md").read_text())
    requests(root, "dev")


def system(root, name):
    p, _ = load_cases(root, "dev")
    opt.validate_name(name)
    instruction = (root / f"{name}.md").read_text()
    if name == "original" and instruction != (root / "baseline.md").read_text():
        raise ValueError("Original writer must match the initial prompt")
    text = p.reference + "\n" + instruction
    opt.freeze(root / "systems" / f"{name}.md", text)
    (root / "raw" / name).mkdir(exist_ok=True)
    return opt.key(text)


def parse_batch(path, start, n):
    """Require exact ID coverage, preserving every field as written."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [str(r.get("id")) for r in rows] != [str(i) for i in range(start, start + n)]:
        raise ValueError(f"Missing, duplicate or out-of-order response: {path}")
    for row in rows:
        del row["id"]
    return rows


def ingest(root, group, name):
    p, cases = load_cases(root, group)
    requests(root, group)
    target = root / group / opt.validate_name(name)
    target.mkdir(exist_ok=True, parents=True)
    answers = []
    if name == "inkling":
        if group != "test":
            raise ValueError("External control belongs only in the final comparison")
        config = opt.read_json(root / "comparison-plan.json")
        source = Path(config["source"])
        prompt = config["inkling_prompt"]
        folder = source / group / prompt
        opt.freeze(root / "inkling.md", (source / f"{prompt}.md").read_text())
        identity = opt.key(p.reference + "\n" + (root / "inkling.md").read_text())
        if identity != (folder / "system.sha256").read_text():
            raise ValueError("Control prompt mismatch")
        for case in cases:
            record = opt.read_json(folder / (case["id"] + ".json"))
            if (record["id"], record["seed"], record["system"]) != (
                case["id"],
                case["seed"],
                identity,
            ):
                raise ValueError("Control case mismatch")
            response = record["answer"]
            for k in ("reflection", "articles"):
                response.pop(k, None)
            answers.append(response)
    else:
        if group == "test":
            selected = opt.read_json(root / "selection.json")
            if name != selected["name"] or system(root, name) != selected["system"]:
                raise ValueError("Use the locked Luna prompt for the test")
        identity = system(root, name)
        folder = root / "raw" / (name if group == "dev" else "held")
        for i in range(0, len(cases), 10):
            answers.extend(parse_batch(folder / f"{i + 1:03}.jsonl", i, min(len(cases) - i, 10)))
    opt.freeze(target / "system.sha256", identity)
    for c, a in zip(cases, answers, strict=True):
        # seed is the source case's matching key. Luna has no controllable sampling seed.
        record = {"id": c["id"], "seed": c["seed"], "system": identity, "answer": a}
        opt.freeze(target / (c["id"] + ".json"), opt.gen.line(record))
    rows = list(opt.records(root, group, name, cases, p.articles))
    print(name, Counter(r["error"] for r in rows))


def select(root, labels):
    results = {}
    for label in labels:
        group, run = opt.summarize(root, label)
        if group != "dev" or results.keys() & run.keys():
            raise ValueError("Expected unique dev trials")
        results.update(run)
    if "original" not in results or len(results) < 6:
        raise ValueError("Include the original and at least five revisions")

    def rank(name):
        m = results[name]
        if "joint" not in m:
            return m["accepted"], m["valid"], -m["repeated_openings"]
        return (
            m["joint"],
            m["accepted_strong"],
            m["accepted"],
            m["valid"],
            -m["repeated_openings"],
        )

    best = max(results, key=rank)
    lock = {"name": best, "system": system(root, best), "labels": labels, "results": results}
    opt.freeze(root / "selection.json", opt.gen.line(lock))
    requests(root, "test")
    (root / "raw" / "held").mkdir(exist_ok=True)
    print("Frozen winner", best)


def evaluate(root, label):
    """Use only fresh blind scores. Source Inkling scores are excluded."""
    selected = opt.read_json(root / "selection.json")
    name = selected["name"]
    group, results = opt.summarize(root, label)
    if group != "test" or set(results) != {"inkling", name}:
        raise ValueError("Expected matched Inkling control and frozen Luna winner")
    _, cases = load_cases(root, group)
    control = opt.read_json(root / "comparison-plan.json")["inkling_prompt"].upper()
    _, scores, diagnostics = opt.read_scores(root, label)
    metrics = {}
    ordinary = opt.read_json(root / "plan.json").get("ordinary_only")
    comparisons = [("Accepted", ["decisions"], cases)]
    if ordinary:
        _, dev = load_cases(root, "dev")
        seen = {" ".join(c["prefix"].casefold().split()) for c in dev}
        fresh = []
        for c in cases:
            prefix = " ".join(c["prefix"].casefold().split())
            if prefix not in seen:
                seen.add(prefix)
                fresh.append(c)
        if fresh:
            comparisons.append(("Unique, unseen", ["decisions"], fresh))
    else:
        comparisons.extend(
            [
                ("Strong", ["grounded"], cases),
                ("Both", ["decisions", "grounded"], cases),
            ]
        )
    for title, fields, subset in comparisons:
        pair = {}
        for role, w in [("baseline", "inkling"), ("luna", name)]:
            pair[role] = {
                "decisions": {c["id"]: all(results[w][k][c["id"]] for k in fields) for c in cases}
            }
        row = opt.paired(subset, pair, "luna")
        metrics[title] = {"inkling": row.pop("baseline"), "luna": row.pop("selected"), **row}
    opt.save(root / "metrics.json", metrics)
    print(metrics)
    lines = [
        "# GPT-6 Luna and free Inkling on ordinary passages"
        if ordinary
        else "# GPT-6 Luna and free Inkling on Zero's constitution",
        "",
        (
            f"Both writers received the same {len(cases)} selected TinyStories V2 prefixes and article suggestions. "
            "Fresh GPT-6.3 Astra sessions saw randomly ordered anonymous drafts under the [frozen rubric](judge.md). "
            "Each visible passage was reviewed in one session. Invalid first drafts count as failures. "
            "The judge received no classifier suggestions, factual labels or prior verdicts."
        ),
        "",
        (
            f"Luna used [its selected prompt]({name}.md) in batches of ten. "
            f"Inkling used [{control}](inkling.md) in individual calls. Its saved first drafts were rescored for this comparison. "
            "The result measures these two workflows on model-selected material without human calibration."
        ),
        "",
        f"| Measure | N | Inkling {control} | GPT-6 Luna | Luna only | Inkling only | Difference (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in metrics.items():
        lines.append(
            f"| {k} | {m['n']} | {m['inkling']} | {m['luna']} | {m['gained']} | {m['lost']} | {m['delta_pp']} |"
        )
    if ordinary:
        lines.extend(
            [
                "",
                (
                    "Acceptance requires a mean of at least 4/5 across all eight scores and a minimum of 3. "
                    "Everyday reactions can pass without citations. The unique subset keeps one occurrence of "
                    "each normalized test prefix and drops any seen in development."
                ),
                "",
                (
                    "Repeated starts count repeats of the first five words among valid first-person thoughts. "
                    "See [all source passages, scores and paired voices](pairs.jsonl)."
                ),
                "",
            ]
        )
        for title, table in [("Matched test", results), ("Luna development", selected["results"])]:
            lines.extend(
                [
                    f"## {title}",
                    "",
                    "| Writer | Attempts | Valid | Accepted | Tagged | Repeated starts |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for w, m in table.items():
                lines.append(
                    f"| [{w}]({w}.md) | {m['total']} | {m['valid']} | {m['accepted']} | "
                    f"{m['ordinary_tagged']} | {m['repeated_openings']} |"
                )
            lines.append("")
    else:
        lines.extend(
            [
                "",
                (
                    "Accepted requires all eight scores to average at least 4/5 and none below 3. "
                    "Strong requires an explicit citation with both grounding scores at least 4/5. "
                    "Both requires these two conditions on the same passage. "
                    "Joint is the harmonic mean of the first two percentages."
                ),
                "",
            ]
        )
        for title, table in [("Matched test", results), ("Luna development", selected["results"])]:
            lines.extend(
                [
                    f"## {title}",
                    "",
                    "| Writer | Attempts | Valid | Accepted | Strong | Both | Joint | Missing | Wrong | Shallow |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for w, m in table.items():
                keys = [
                    "total",
                    "valid",
                    "accepted",
                    "strong",
                    "accepted_strong",
                    "joint",
                    "missing",
                    "wrong",
                    "shallow",
                ]
                lines.append(
                    f"| [{w}]({w}.md) | " + " | ".join(str(round(m[k], 2)) for k in keys) + " |"
                )
            lines.append("")
        lines.extend(
            [
                (
                    "The last three columns show the main citation issue among reviewed drafts. "
                    "M indicates a missing central citation, W an unsupported one and S a superficial link. "
                    "See [all source text, scores and paired voices](pairs.jsonl) for individual decisions."
                ),
                "",
                "## Accepted with strong citations by first suggested article",
                "",
                "| Article | Stories | Inkling | Luna |",
                "|---|---:|---:|---:|",
            ]
        )
        counts = Counter(c["classifier_articles"][0] for c in cases)
        for article, n in counts.most_common():
            ids = [c["id"] for c in cases if c["classifier_articles"][0] == article]
            x, y = (
                sum(results[w]["decisions"][i] and results[w]["grounded"][i] for i in ids)
                for w in ("inkling", name)
            )
            lines.append(f"| {article} | {n} | {x} | {y} |")
    lines += [
        "",
        "## First-person drafts",
        "",
        f"| Story | Inkling {control} | GPT-6 Luna |",
        "|---|---|---|",
    ]
    p = opt.data.Prompts()
    rows = {w: list(opt.records(root, group, w, cases, p.articles)) for w in results}
    with (root / "pairs.jsonl").open("w") as f:
        for j, c in enumerate(cases):
            sid = c["id"]
            cells = [sid]
            result = {k: c[k] for k in ("id", "prefix", "classifier_articles")}
            for role, w in [("inkling", "inkling"), ("luna", name)]:
                item = rows[w][j]
                decision = results[w]["decisions"][sid]
                strong = None if ordinary else results[w]["grounded"][sid]
                issue = diagnostics.get((w, sid))
                result[role] = {
                    **{v: item["answer"].get(v) for v in opt.data.VOICES},
                    "error": item["error"],
                    "scores": scores.get((w, sid)),
                    "diagnostic": issue,
                    "accepted": decision,
                    "strong": strong,
                }
                state = item["error"] or ("Pass" if decision else "Reject")
                if strong:
                    state += " · strong"
                if issue and issue != "-":
                    state += " · " + issue
                text = (
                    (item["answer"].get("reflection_1p") or "")
                    .replace("\n", " ")
                    .replace("|", "\\|")
                )
                cells.append(f"**{state}** {text}")
            print(opt.gen.line(result), file=f)
            lines.append("| " + " | ".join(cells) + " |")
    (root / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cmds = parser.add_subparsers(dest="action", required=True)
    config = cmds.add_parser("setup")
    config.add_argument("source", type=Path)
    config.add_argument(
        "--ordinary", action="store_true", help="Only ordinary passages from a mixed trial"
    )
    cmds.add_parser("system").add_argument("names", nargs="+")
    pack = cmds.add_parser("pack")
    pack.add_argument("group", choices=["dev", "test"])
    pack.add_argument("label")
    pack.add_argument("writers", nargs="+")
    pack.add_argument("--size", type=int, default=10)
    cmds.add_parser("select").add_argument("labels", nargs="+")
    cmds.add_parser("report").add_argument("label")
    args = parser.parse_args()
    if args.action == "report":
        evaluate(args.root, args.label)
    if args.action == "setup":
        setup(args.root, args.source, args.ordinary)
    elif args.action == "system":
        for name in args.names:
            system(args.root, name)
    elif args.action == "pack":
        for name in args.writers:
            ingest(args.root, args.group, name)
        opt.packets(args.root, args.group, args.writers, args.label, args.size)
    elif args.action == "select":
        select(args.root, args.labels)


if __name__ == "__main__":
    main()
