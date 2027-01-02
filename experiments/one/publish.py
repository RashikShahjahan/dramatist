"""Review complete lineages offline, then publish only eligible closed windows."""

import json
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

from dramatist.common.records import save
from dramatist.simulation.browsing import SEARCH_URL, Failure, Find, Page, Scroll, Search, Visit
from dramatist.simulation.experience import compact
from dramatist.simulation.exploration import snapshots

from .filter import normalize, opening_phrases, repetitions
from .journal import Life, sha


def stats(trace, start):
    counts = Counter()
    domains = set()
    ages = []
    pages, queries = set(), set()
    quiet = 0
    for i, event in enumerate(trace.events, 1):
        action, result = event.decision.action, event.result
        if i > start:
            quiet = 0 if action else quiet + 1
            counts["longest_quiet"] = max(counts["longest_quiet"], quiet)
            counts["quiet"] += not action
            counts["searches"] += isinstance(action, Search)
            counts["visits"] += isinstance(action, Visit)
            counts["scrolls"] += isinstance(action, Scroll)
            counts["finds"] += isinstance(action, Find)
            counts["find_misses"] += isinstance(action, Find) and isinstance(result, Failure)
            counts["failures"] += isinstance(result, Failure) and not isinstance(action, Find)
            counts["search_returns"] += (
                isinstance(action, Search) and normalize(action.query) in queries
            )
            counts["page_returns"] += (
                not isinstance(action, (Find, Scroll))
                and isinstance(result, Page)
                and result.url in pages
            )
            ages.extend(i - trace.graph.nodes[j].formed for j in event.recalled)
            if result:
                domains.add(urlsplit(result.url).hostname)
        if isinstance(result, Page):
            pages.add(result.url)
        if isinstance(action, Search):
            queries.add(normalize(action.query))
    return dict(
        counts, graph_size=len(trace.graph.nodes), recall_ages=ages, domains=sorted(domains)
    )


def review(life, openings, limit, verdicts, queue):
    trace = life.trace
    rows = []
    held = set()
    status = "candidate"
    end = 0
    reject = None
    for step, (key, reasons) in enumerate(zip(life.keys, repetitions(trace), strict=True), 1):
        if step == 1:
            phrases = opening_phrases(trace.events[0].decision.thought)
            openings.update(phrases)
            if any(openings[p] > limit for p in phrases):
                reasons.append("overused_opening")
        verdict = verdicts.get(key)
        if verdict == "reject" and reject is None:
            reject = step
            status = "discarded"
        elif status != "discarded" and reasons and verdict is None:
            status = "held"
            held.add(step)
        if status == "candidate":
            end = step
        rows.append(
            {"step": step, "id": key, "reasons": reasons, "verdict": verdict, "status": status}
        )
    if held:
        for step, past in enumerate(snapshots(trace), 1):
            if step in held:
                item = dict(
                    rows[step - 1],
                    root=life.root["root"],
                    state=past.visible(),
                    decision=trace.events[step - 1].decision.model_dump(mode="json"),
                )
                print(compact(item), file=queue)
    return rows, end, reject, len(held)


def usage(db):
    """Include retries and abandoned branches in the cost denominators."""
    totals = defaultdict(Counter)
    for root, kind, raw in db.execute(
        "SELECT root,kind,data FROM log JOIN branches ON branches.id=log.branch"
    ):
        data = json.loads(raw)
        counts = totals[root]
        if kind.endswith("_pending"):
            if kind.startswith("teacher-"):
                counts["teacher_requests"] += 1
            elif data["request"].startswith(SEARCH_URL + "?"):
                counts["search_requests"] += 1
            else:
                counts["page_requests"] += 1
            counts["retries"] += bool(data["retry"])
        elif kind.startswith("teacher-"):
            for key, value in data["response"]["usage"].items():
                if type(value) is int:
                    counts[key] += value
        elif kind in ("invalid", "pause"):
            counts[kind] += 1
        counts["response_seconds"] += data.get("seconds", 0)
    return totals


def screen(db, plan, codec, folder, verdicts):
    previous = dict(db.execute("SELECT key,verdict FROM reviews"))
    if not isinstance(verdicts, dict) or any(
        v not in ("keep", "reject") or previous.get(k, v) != v for k, v in verdicts.items()
    ):
        raise ValueError("Expected consistent keep/reject verdicts")
    pending = set(verdicts)
    records = []
    groups = defaultdict(list)
    pages = defaultdict(set)
    domains = defaultdict(set)
    openings = Counter()
    counts = Counter()
    costs = usage(db)
    forks = []
    with (folder / "queue.jsonl").open("w") as queue:
        for root in plan["roots"]:
            windows = []

            def measure(window, life, windows=windows):
                start = windows[-1]["through"] if windows else 0
                through = len(life.keys)
                fill = window["length"] / plan["context"]
                windows.append(
                    dict(
                        number=window["number"],
                        first=start + 1,
                        through=through,
                        fill=fill,
                        early=fill < 0.9,
                        signature=sha(compact(window["ids"])),
                        **stats(life.trace, start),
                    )
                )

            life = Life.restore(db, root, codec, on_window=measure)
            pending.difference_update(life.keys)
            rows, end, reject, queued = review(
                life, openings, plan["filter"]["opening_limit"], previous | verdicts, queue
            )
            rec = dict(
                root,
                branch=life.branch,
                usage=costs[root["root"]],
                windows=windows,
                steps=rows,
                candidate_through=end,
                tail=len(rows) - (windows[-1]["through"] if windows else 0),
            )
            records.append(rec)
            counts.update(row["status"] for row in rows)
            counts["queued"] += queued
            counts["attempted_lives"] += bool(rows or rec["usage"])
            counts["closed"] += len(windows)
            if reject:
                forks.append((root["root"], life.branch, reject - 1))
                rec["resume_through"] = reject - 1
            if rows:
                groups["life", life.signature.hexdigest()].append((rec, 1))
            for w in windows:
                groups["window", w["signature"]].append((rec, w["number"]))
            for event in life.trace.events:
                if isinstance(event.result, Page):
                    pages[root["split"]].add(event.result.url)
                    domains[root["split"]].add(urlsplit(event.result.url).hostname)
    if pending:
        raise ValueError("Unknown or stale verdict IDs")
    for (kind, signature), matches in groups.items():
        if len(matches) < 2:
            continue
        cross = len({rec["split"] for rec, _ in matches}) > 1
        for rec, number in matches if cross else matches[1:]:
            rec.setdefault("duplicates", []).append(
                {"kind": kind, "signature": signature, "number": number, "cross_split": cross}
            )
    overlap = [
        {
            "splits": [a, b],
            "pages": len(pages[a] & pages[b]),
            "domains": len(domains[a] & domains[b]),
        }
        for a, b in combinations(sorted(pages), 2)
    ]
    return records, counts, overlap, forks


def export(db, plan, codec, folder, records, counts):
    owned = set()
    totals = defaultdict(Counter)
    with (folder / "spans.jsonl").open("w") as audit:
        for rec in records:
            split = rec["split"]
            stop = min(
                (d["number"] for d in rec.get("duplicates", [])), default=len(rec["windows"]) + 1
            )
            exported = 0
            for w in rec["windows"]:
                if w["through"] > rec["candidate_through"] or w["number"] >= stop:
                    break
                keys = [row["id"] for row in rec["steps"][w["first"] - 1 : w["through"]]]
                (packed,) = db.execute(
                    "SELECT closed FROM steps WHERE key=?", (keys[-1],)
                ).fetchone()
                window = json.loads(packed)
                if [s["id"] for s in window["spans"]] != keys or owned.intersection(keys):
                    raise ValueError("Missing or repeated loss span")
                owned.update(keys)
                name = f"{rec['root']}-{w['number']:04d}"
                pad = codec.tokenizer.token_to_id("<|pad|>")
                ids = window["ids"] + [pad] * (plan["context"] - window["length"])
                row = {
                    "window": name,
                    "ids": ids,
                    "positions": window["positions"],
                    "length": window["length"],
                }
                with (folder / f"{split}.jsonl").open("a") as shard:
                    print(compact(row), file=shard)
                print(
                    compact({"window": name, "split": split, "spans": window["spans"]}), file=audit
                )
                totals[split].update(windows=1, targets=len(row["positions"]), decisions=len(keys))
                exported += 1
            rec["exported"] = exported
            rec["unused_quota"] = max(0, rec["depth"] - exported)
            counts["accepted_lives"] += bool(exported)
            counts["completed_lives"] += exported >= rec["depth"]
            counts["published"] += exported
    return totals


def publish(db, plan, codec, output, verdicts=None):
    if output.exists():
        raise ValueError("Use a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    verdicts = {} if verdicts is None else verdicts
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        records, counts, overlap, forks = screen(db, plan, codec, folder, verdicts)
        totals = export(db, plan, codec, folder, records, counts)
        report = {
            "plan": sha(compact(plan)),
            "counts": counts,
            "splits": totals,
            "overlap": overlap,
            "lives": records,
        }
        save(folder / "summary.json", report)
        with db:
            db.executemany("INSERT OR IGNORE INTO reviews VALUES (?,?)", verdicts.items())
            db.executemany("INSERT INTO branches(root,parent,fork) VALUES (?,?,?)", forks)
        folder.rename(output)
    return report
