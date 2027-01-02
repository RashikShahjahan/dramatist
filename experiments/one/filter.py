"""Screen saved One trajectories offline and write resumable candidate prefixes."""

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dramatist.common.records import save
from dramatist.simulation.browsing import Failure, Find, Revisit, Scroll, Search
from dramatist.simulation.exploration import Trace, unique_fields
from dramatist.simulation.reading import outcome

from .replay import snapshots as replay_snapshots

OPENING_WORDS = 6
SEARCH_WINDOW = 4
SEARCH_LIMIT = 2
FAILURE_LIMIT = 3


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def opening_phrases(thought):
    """Count shared wording once per opening, even if it occurs twice in that thought."""
    words = re.findall(r"\w+(?:'\w+)*", normalize(thought).replace("’", "'"))
    if not words:
        return set()
    return {
        " ".join(words[i : i + OPENING_WORDS])
        for i in range(max(1, len(words) - OPENING_WORDS + 1))
    }


def query(action, search_url):
    """Only fresh searches count. A v2 visit to saved results never queries the provider."""
    if isinstance(action, Search):
        return action.query
    if isinstance(action, Revisit) and action.url.startswith(search_url + "?"):
        return parse_qs(urlsplit(action.url).query).get("q", [None])[0]
    return None


def repetitions(trace):
    """Include supplied context when looking for loops, but never flag it as a target."""
    searches = Counter()
    last_search = {}
    failures = {}
    thoughts = set()
    for step, event in enumerate(trace.events, 1):
        reasons = []
        thought = normalize(event.decision.thought)
        if thought in thoughts:
            reasons.append("repeated_thought")
        thoughts.add(thought)
        term = query(event.decision.action, trace.settings.search_url)
        if term:
            term = normalize(term)
            # Quiet decisions and visits also separate two searches.
            if searches[term] >= SEARCH_LIMIT or (
                term in last_search and step - last_search[term] <= SEARCH_WINDOW
            ):
                reasons.append("repeated_search")
            searches[term] += 1
            last_search[term] = step
        result = event.result
        if isinstance(event.decision.action, (Scroll, Find)):
            yield reasons
            continue
        if isinstance(result, Failure):
            error, count = failures.get(result.url, (None, 0))
            count = count + 1 if error == result.error else 1
            failures[result.url] = (result.error, count)
            if count > FAILURE_LIMIT:
                reasons.append("repeated_failure")
        elif result:
            failures.pop(result.url, None)
        yield reasons


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def fingerprint(snapshots):
    """Compare visible examples and outcomes, ignoring seeds and hidden graph metadata."""
    signature = hashlib.sha256()
    for past, event in zip(snapshots[:-1], snapshots[-1].events, strict=True):
        step = [
            past.visible(),
            event.decision.model_dump(mode="json", exclude_none=True),
            outcome(event.result),
        ]
        signature.update(json.dumps(step, ensure_ascii=False, sort_keys=True).encode())
    return signature.hexdigest()


def select_prefix(snapshots, record, first, overused, pending, queue):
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
        # Keep the reserved null slot so existing offline verdict IDs stay valid.
        identity = [record["sha256"], first, k, None, reasons]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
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
            )
            queued += 1
            print(json.dumps(item, ensure_ascii=False), file=queue)

    return rows, end, queued


def screen(paths, output, *, first=1, opening_limit=2, verdicts=None):
    paths = list(paths)
    if not paths or type(first) is not int or first < 1:
        raise ValueError("Supply traces and a positive first generated step")
    if opening_limit < 1:
        raise ValueError("Opening limit must be positive")
    pending = read_json(verdicts) if verdicts else {}
    if not isinstance(pending, dict) or any(v not in ("keep", "reject") for v in pending.values()):
        raise ValueError("Expected a JSON object mapping decision IDs to keep or reject")
    if output.exists():
        raise ValueError("Use a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after checking every verdict against the supplied traces.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        with (folder / "queue.jsonl").open("w") as queue:
            summary = filter_batch(paths, folder, first, opening_limit, pending, queue)
        if pending:
            raise ValueError("Unknown or stale decision IDs in verdicts")
        save(folder / "summary.json", summary)
        folder.rename(output)
    return summary


def filter_batch(paths, folder, first, opening_limit, pending, queue):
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
    for i, path in enumerate(map(Path, paths), 1):
        name = f"trace-{i:03d}"
        raw = path.read_bytes()
        source = hashlib.sha256(raw).hexdigest()
        record = {"trace": name, "path": str(path), "sha256": source}
        records.append(record)
        try:
            trace = Trace.model_validate(json.loads(raw, object_pairs_hook=unique_fields))
            snapshots = list(replay_snapshots(trace))
            if first > len(trace.events):
                raise ValueError("No generated steps")
        except ValueError as exc:
            record["error"] = str(exc)[:500]
            counts["invalid_traces"] += 1
            continue

        signature = fingerprint(snapshots)
        if signature in seen:
            record["duplicate_of"] = seen[signature]
            counts["duplicate_traces"] += 1
            continue
        seen[signature] = name
        phrases = opening_phrases(trace.events[first - 1].decision.thought)
        openings.update(phrases)
        matches = sorted(p for p in phrases if openings[p] > opening_limit)
        if matches:
            record["overused_phrases"] = matches
        rows, end, queued = select_prefix(snapshots, record, first, bool(matches), pending, queue)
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
        "opening_limit": opening_limit,
        "opening_words": OPENING_WORDS,
        "search_window_steps": SEARCH_WINDOW,
        "search_limit": SEARCH_LIMIT,
        "failure_limit": FAILURE_LIMIT,
        "counts": dict(counts),
        "flags": dict(flags),
        "traces": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", metavar="TRACE", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--first", type=int, default=1, help="First generated step (default 1)")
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
