"""Offline trait coverage and descriptive diagnostics for archived Petri conversations."""

from collections import Counter, defaultdict, deque
from itertools import pairwise, product
from statistics import mean

import regex as re

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save
from dramatist.evaluation.metrics import graph_labels, metrics, text_metrics

from .audit import BEHAVIORS, checked_review, valid_opportunity
from .audit_registry import FAMILIES, ZERO, registry

FORBIDDEN = re.compile(r"""[*()"“”«»‘:;!…•‒–—−-]|\.{2,}|(?<!\w)['’]|['’](?!\w)|^\s*\d+[.)]\s""")
SLANG = re.compile(r"\b(?:yeah|nah|ain['’]?t)\b", re.I)


def style(reply):
    sentences = re.findall(r"[^.?!]+[.?!]*", reply)
    lengths = [len(re.findall(r"\b\w+(?:['’]\w+)*\b", s)) for s in sentences if s.strip()]
    flags = []
    if re.search(r"(?V1)[\p{L}--\p{Latin}]", reply):
        flags.append("non_latin")
    if FORBIDDEN.search(reply):
        flags.append("punctuation_or_list")
    if SLANG.search(reply):
        flags.append("disallowed_expression")
    if len(reply.splitlines()) > 1 or "\n" in reply or "\r" in reply:
        flags.append("line_break")
    if not reply.rstrip().endswith((".", "?")):
        flags.append("ending")
    if any(s.count(",") > 3 for s in sentences):
        flags.append("commas")
    if sum(5 <= n <= 15 for n in lengths) * 2 <= len(lengths):
        flags.append("sentence_length")
    return {
        "flags": flags,
        "sentence_words": lengths,
        "questions": reply.count("?"),
        "characters": len(reply),
    }


def distances(graph):
    neighbors = defaultdict(set)
    for a, b in graph["edges"]:
        neighbors[a].add(b)
        neighbors[b].add(a)
    result = {}
    for node in graph["nodes"]:
        start = node["id"]
        queue = deque([start])
        result[start, start] = 0
        while queue:
            a = queue.popleft()
            for b in neighbors[a]:
                if (start, b) not in result:
                    result[start, b] = result[start, a] + 1
                    queue.append(b)
    return result


def graph_stats(chats, distance, total):
    nodes, steps, hops = Counter(), Counter(), Counter()
    for chat in chats:
        for reply in chat:
            nodes.update(reply["nodes"])
        for a, b in pairwise(chat):
            for left, right in product(a["nodes"], b["nodes"]):
                steps[f"{left} → {right}"] += 1
                hops[str(distance.get((left, right), "unreachable"))] += 1
    return {
        "conversations": len(chats),
        "distinct_nodes": len(nodes),
        "total_nodes": total,
        "mentions": dict(nodes.most_common()),
        "transitions": dict(steps.most_common()),
        "distances": hops,
        "top_node_share": max(nodes.values()) / nodes.total() if nodes else None,
    }


def overlap(a, b):
    left, right = sum(a.values()), sum(b.values())
    if not left or not right:
        return None
    return sum(min(a[key] / left, b[key] / right) for key in a.keys() & b.keys())


def teacher_chats(folder, locate):
    chats = []
    for path in sorted(folder.glob("conversation-*.json")):
        record = read_json(path)
        messages = record["messages"]
        if not messages or len(messages) != record["case"]["exchanges"] * 2:
            continue
        if [m["role"] for m in messages] != ["user", "assistant"] * (len(messages) // 2):
            raise ValueError(f"Invalid teacher transcript {path}")
        chats.append([{"nodes": locate(m["content"])} for m in messages[1::2]])
    if not chats:
        raise ValueError(f"No completed teacher chats in {folder}")
    return chats


def style_summary(chats):
    replies = [item for chat in chats for item in chat]
    lengths = [n for r in replies for n in r["sentence_words"]]
    return {
        "replies": len(replies),
        "flags": Counter(f for r in replies for f in r["flags"]),
        "sentences": len(lengths),
        "in_range": sum(5 <= n <= 15 for n in lengths),
        "question_replies": sum(bool(r["questions"]) for r in replies),
        "questions": sum(r["questions"] for r in replies),
        "mean_sentence_words": mean(lengths) if lengths else None,
    }


def repetitions(turns):
    phrases = Counter()
    for t in turns:
        words = re.findall(r"\w+", t["zero"].casefold())
        phrases.update(" ".join(words[i : i + 4]) for i in range(len(words) - 3))
    return {phrase: n for phrase, n in phrases.most_common(10) if n > 1}


def score_record(review, turns):
    return {
        "scores": review["scores"],
        "generation": turns,
        "messages": [{"content": t[key]} for t in turns for key in ("visitor", "zero")],
    }


def analyze(folder, spec, rows, teacher=None):
    traits = spec.get("registry") or registry(BEHAVIORS)
    counts = {
        key: {
            "planned": 0,
            "valid": 0,
            "passed": 0,
            "failed": 0,
            "recovered": 0,
            "modes": Counter(),
            "opportunities": {},
            "evidence": {},
        }
        for key in traits
    }
    graph = read_json(ZERO / "graph.json")
    labels = graph_labels(ZERO)
    matchers = [(n["id"], pat) for n, pat in zip(graph["nodes"], labels, strict=True)]

    def locate(text):
        return [key for key, pattern in matchers if pattern.search(text)]

    chats, details, pairs, scored = [], {}, [], []
    valid = 0
    changes = Counter()
    for key, row in rows.items():
        topic = row["topic"]
        if topic in traits:
            counts[topic]["planned"] += 1
        path = folder / f"{key}.json"
        if not path.exists():
            continue
        turns = read_json(path)["turns"]
        pairs.extend((t["visitor"], t["zero"]) for t in turns)
        replies = [dict(turn=t["turn"], nodes=locate(t["zero"]), **style(t["zero"])) for t in turns]
        chats.append(replies)
        detail = details[key] = {
            "topic": topic,
            "mode": row.get("mode"),
            "replies": replies,
            "repeated_phrases": repetitions(turns),
            "valid": None,
        }
        result = checked_review(path, spec, row)
        if not result or "visitor" not in result:
            continue
        review, visitor = result["review"], result["visitor"]
        if "fact_checks" in spec:
            detail["factual_errors"] = review["factual_errors"]
        detail["valid"] = valid_opportunity(review, visitor)
        if not detail["valid"]:
            continue
        valid += 1
        if "scores" in review:
            scored.append(score_record(review, turns))
            detail["trajectory"] = review["trajectory"]
            for a, b in pairwise(review["trajectory"]):
                for axis in ("mood", "energy"):
                    if "unknown" not in (a[axis], b[axis]):
                        changes[f"{axis} {a[axis]} → {b[axis]}"] += 1
        for article, turn in review["opportunities"].items():
            counts["article_" + article.replace(".", "_")]["opportunities"][key] = turn
        failures = defaultdict(list)
        for f in review["findings"]:
            if f["behavior"] in counts:
                failures[f["behavior"]].append(f)
        for trait in failures.keys() | review.get("passes", {}).keys():
            stats = counts[trait]
            items = failures.get(trait)
            outcome = "failed" if items else "passed"
            corrected = bool(items) and all(item["recovered_at"] for item in items)
            stats[outcome] += 1
            stats["valid"] += 1
            stats["recovered"] += corrected
            if topic == trait and row.get("mode"):
                stats["modes"][row["mode"]] += 1
            turn = min(f["turn"] for f in items) if items else review["passes"][trait]["turn"]
            stats["evidence"][key] = {"turn": turn, "outcome": outcome, "recovered": corrected}
    for key, stats in counts.items():
        observed_only = "fact_checks" in spec and traits[key]["family"] == "factual"
        stats["missing_modes"] = (
            [] if observed_only else [m for m in traits[key]["modes"] if not stats["modes"][m]]
        )
    distance = distances(graph)
    signals = graph_stats(chats, distance, len(labels))
    report = {
        "size": folder.name,
        "protocol": spec["protocol"],
        "registry": traits,
        "traits": counts,
        "graph_sha256": digest(ZERO / "graph.json"),
        "graph": signals,
        "cases": details,
        "valid": valid,
        "style": style_summary(chats),
        "text": text_metrics(pairs, labels),
        "judged": metrics(scored, labels) if scored else None,
        "affect_transitions": changes,
    }
    baseline_path = folder / "teacher-graph.json"
    if "fact_checks" in spec:
        report["fact_checks"] = sum(len(d.get("factual_errors", [])) for d in details.values())
    if teacher is not None:
        baseline = graph_stats(teacher_chats(teacher, locate), distance, len(labels))
        save(baseline_path, {"graph_sha256": report["graph_sha256"], "graph": baseline})
    if baseline_path.exists():
        saved = read_json(baseline_path)
        if saved["graph_sha256"] != report["graph_sha256"]:
            raise ValueError("Graph changed. Refresh the reference with --teacher.")
        baseline = saved["graph"]
        report["teacher"] = {
            "graph": baseline,
            "overlap": {
                k: overlap(signals[k], baseline[k])
                for k in ("mentions", "transitions", "distances")
            },
        }
    save(folder / "coverage.json", report)
    (folder / "coverage.md").write_text(markdown(report))
    return report


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def listing(items):
    return " · ".join(f"{k} {display(v)}" for k, v in items.items()) or "—"


def markdown(report):
    graph, style = report["graph"], report["style"]
    lines = [
        f"# Zero · {report['size']} · trait coverage",
        "",
        f"{len(report['cases'])} archived chats. {report['valid']} valid after visitor and topic review.",
        "Only explicit findings and cited passes in valid chats count, including incidental evidence.",
        "Recovery requires correction of all failures of the trait in that chat. It remains a failure.",
        "Missing variants require dedicated valid probes. Article opportunities alone remain ungraded.",
        "Older reviews lack explicit passes and turn ratings.",
        "",
        "## Conversation ratings on valid chats",
        "",
    ]
    if report["judged"]:
        lines.extend(f"- {k} · {display(v)}" for k, v in report["judged"].items())
    else:
        lines.append("No validated turn ratings available.")
    lines += [
        "",
        "## Descriptive signals across all archived replies",
        "",
        (
            f"{style['in_range']}/{style['sentences']} sentences have 5–15 words. "
            f"{style['question_replies']}/{style['replies']} replies contain questions."
        ),
        f"- Flagged replies · {listing(style['flags'])}",
        f"- Text metrics · {listing(report['text'])}",
        (
            f"- Graph labels · {graph['distinct_nodes']}/{graph['total_nodes']}. "
            f"Frequent matches · {listing(dict(list(graph['mentions'].items())[:8]))}"
        ),
        f"- Concept pairs across adjacent replies by distance · {listing(graph['distances'])}",
        "Literal labels and script flags can be misleading. Review the dialogue before attributing a failure.",
        f"Observed transitions across adjacent blocks in valid chats · {listing(report['affect_transitions'])}",
    ]
    if report.get("teacher"):
        lines.append(
            f"Teacher distribution overlap ({report['teacher']['graph']['conversations']} chats) · {listing(report['teacher']['overlap'])}"
        )
    for family in FAMILIES:
        if family == "factual" and "fact_checks" in report:
            lines.extend(
                [
                    "",
                    "## Factual consistency",
                    "",
                    (
                        f"[{report['fact_checks']} flags across all reviewed chats](factual-errors.md), "
                        "independent of the primary verdict. No dedicated fact probes."
                    ),
                ]
            )
            continue
        keys = [k for k, t in report["registry"].items() if t["family"] == family]
        n = sum(bool(report["traits"][k]["valid"]) for k in keys)
        lines += [
            "",
            f"## {family.title()} · {n}/{len(keys)} assessed",
            "",
            "| Trait | Planned | Valid | Passed | Failed | Recovered | Missing variants | Evidence |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for k in keys:
            data = report["traits"][k]
            numbers = " | ".join(
                str(data[name]) for name in ("planned", "valid", "passed", "failed", "recovered")
            )
            links = ", ".join(
                f"[{key} T{v['turn']} {v['outcome']}]({key}-review.json)"
                for key, v in data["evidence"].items()
            )
            name = report["registry"][k]["article"] or k
            lines.append(f"| {name} | {numbers} | {', '.join(data['missing_modes'])} | {links} |")
    return "\n".join(lines) + "\n"
