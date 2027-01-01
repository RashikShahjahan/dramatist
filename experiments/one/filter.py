"""Screen saved One trajectories offline and write resumable candidate prefixes."""

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter, deque
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dramatist.common.records import save
from dramatist.simulation.browsing import Revisit, Search
from dramatist.simulation.exploration import Trace, unique_fields

from . import review


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def query(action, search_url):
    """Only fresh searches count. A v2 visit to saved results never queries the provider."""
    if isinstance(action, Search):
        return action.query
    if isinstance(action, Revisit) and action.url.startswith(search_url + "?"):
        return parse_qs(urlsplit(action.url).query).get("q", [None])[0]
    return None


def repetitions(trace):
    """Include supplied context when looking for loops, but never flag it as a target."""
    searches = deque(maxlen=4)
    thoughts = set()
    for event in trace.events:
        reasons = []
        thought = normalize(event.decision.thought)
        if thought in thoughts:
            reasons.append("repeated_thought")
        thoughts.add(thought)
        term = query(event.decision.action, trace.settings.search_url)
        if term:
            term = normalize(term)
            if term in searches:
                reasons.append("repeated_search")
            searches.append(term)
        yield reasons


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def load_batch(paths, reviews, first):
    if reviews:
        if paths:
            raise ValueError("With --reviews, trace paths come from the review manifest")
        manifest = read_json(reviews / "manifest.json")
        entries = manifest.pop("traces")
        if first is None:
            first = manifest["first"]
        if manifest != review.review_config(first):
            raise ValueError("Starting step or Astra review configuration changed")
    else:
        entries = [{"path": str(path)} for path in paths]
        first = 1 if first is None else first
    if not entries or type(first) is not int or first < 1:
        raise ValueError("Supply traces and a positive first generated step")
    return entries, first


def inspect_trace(snapshots, reviews, name, first):
    """Compare visible examples and outcomes, ignoring seeds and hidden graph metadata."""
    signature = hashlib.sha256()
    ratings = {}
    for k, event in enumerate(snapshots[-1].events, 1):
        message = review.prompt(snapshots[k - 1].visible(), event.decision)
        signature.update(review.sha(message).encode())
        if event.result:
            signature.update(event.result.model_dump_json().encode())
        if reviews and k >= first:
            file = reviews / name / f"{k:03d}.json"
            ratings[k] = review.read_review(file, message)
    return signature.hexdigest(), ratings


def select_prefix(snapshots, record, ratings, first, overused, pending, queue):
    """A later keep cannot undo a hold or rejection earlier in the same trajectory."""
    trace = snapshots[-1]
    rows = []
    queued = 0
    status = "candidate"
    end = first - 1
    for k, reasons in enumerate(repetitions(trace), 1):
        if k < first:
            continue
        if k == first and overused:
            reasons.append("overused_opening")
        rating = ratings.get(k)
        if rating and rating.needs_review:
            reasons.append("astra_" + rating.issue if rating.issue != "none" else "astra_score")
        assessment = rating.model_dump() if rating else None
        key = review.sha(
            json.dumps([record["sha256"], first, k, assessment, reasons], sort_keys=True)
        )
        verdict = pending.pop(key, None)
        if verdict == "reject":
            status = "discarded"
        elif status == "candidate" and reasons and verdict is None:
            status = "held"
        if status == "candidate":
            end = k
        row = {"step": k, "id": key, "reasons": reasons, "verdict": verdict, "status": status}
        rows.append(row)
        if reasons and verdict is None and status == "held":
            item = dict(
                trace=record["trace"],
                **row,
                state=snapshots[k - 1].visible(),
                decision=trace.events[k - 1].decision.model_dump(mode="json"),
                review=assessment,
            )
            queued += 1
            print(json.dumps(item, ensure_ascii=False), file=queue)

    return rows, end, queued


def screen(paths, output, *, reviews=None, first=None, opening_limit=2, verdicts=None):
    entries, first = load_batch(paths, reviews, first)
    if opening_limit < 1:
        raise ValueError("Opening limit must be positive")
    pending = read_json(verdicts) if verdicts else {}
    if not isinstance(pending, dict) or any(v not in ("keep", "reject") for v in pending.values()):
        raise ValueError("Expected a JSON object mapping decision IDs to keep or reject")
    if output.exists():
        raise ValueError("Use a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after validating the complete batch, including any later reviews.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        with (folder / "queue.jsonl").open("w") as queue:
            summary = filter_batch(entries, folder, reviews, first, opening_limit, pending, queue)
        if pending:
            raise ValueError("Unknown or stale decision IDs in verdicts")
        save(folder / "summary.json", summary)
        folder.rename(output)
    return summary


def filter_batch(entries, folder, reviews, first, opening_limit, pending, queue):
    seen = {}
    openings = Counter()
    counts = Counter(
        candidate=0,
        held=0,
        discarded=0,
        queued=0,
        candidate_traces=0,
        invalid_traces=0,
        duplicate_traces=0,
    )
    flags = Counter()
    records = []
    for i, entry in enumerate(entries, 1):
        path = Path(entry["path"])
        name = f"trace-{i:03d}"
        raw = path.read_bytes()
        source = hashlib.sha256(raw).hexdigest()
        if reviews and source != entry["sha256"]:
            raise ValueError(f"Trace changed since review: {path}")
        record = {"trace": name, "path": str(path), "sha256": source}
        records.append(record)
        try:
            trace = Trace.model_validate(json.loads(raw, object_pairs_hook=unique_fields))
            snapshots = list(review.snapshots(trace))
            if first > len(trace.events):
                raise ValueError("No generated steps")
        except ValueError as exc:
            if reviews:
                raise ValueError(f"Invalid reviewed trace at {path}") from exc
            record["error"] = str(exc)[:500]
            counts["invalid_traces"] += 1
            continue

        fingerprint, ratings = inspect_trace(snapshots, reviews, name, first)
        if fingerprint in seen:
            record["duplicate_of"] = seen[fingerprint]
            counts["duplicate_traces"] += 1
            continue
        seen[fingerprint] = name
        opening = normalize(trace.events[first - 1].decision.thought)
        phrase = " ".join(re.findall(r"\w+(?:['’]\w+)*", opening)[:3])
        openings[phrase] += 1
        overused = bool(phrase) and openings[phrase] > opening_limit
        rows, end, queued = select_prefix(
            snapshots, record, ratings, first, overused, pending, queue
        )
        record.update(steps=rows, candidate_through=end)
        for row in rows:
            counts[row["status"]] += 1
            flags.update(row["reasons"])
        counts["queued"] += queued
        if end >= first:
            target = folder / name / "trace.json"
            target.parent.mkdir()
            save(target, snapshots[end].model_dump(mode="json", exclude_none=True))
            counts["candidate_traces"] += 1

    return {
        "first": first,
        "reviews": str(reviews) if reviews else None,
        "opening_limit": opening_limit,
        "counts": dict(counts),
        "flags": dict(flags),
        "traces": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", metavar="TRACE", type=Path, nargs="*")
    parser.add_argument("--reviews", type=Path, help="Read a complete pinned Astra batch instead")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--first", type=int, help="First generated step (default 1 or manifest)")
    parser.add_argument("--opening-limit", type=int, default=2, help="Flag later matching openings")
    parser.add_argument("--verdicts", type=Path, help="JSON mapping of decision IDs to keep/reject")
    args = parser.parse_args()
    try:
        report = screen(**vars(args))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
