"""Validate the 8B journals and apply the radar's existing follow-up procedure."""

import argparse
import fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dramatist.common.profiles import read_json
from dramatist.common.records import digest

from . import audit, audit_facts, audit_radar_update, visitor_v3
from . import audit_fact_review as facts
from . import audit_followup as followup
from . import audit_regrade as regrade
from . import original_zero as zero
from . import visitor_review as blind
from .original_zero import SIZE
from .visitor_review import require


def verify(root, spec, rows):
    folder = root / SIZE
    runtime = read_json(root / "runtime.json")
    require(
        runtime
        == {
            "dtype": "torch.bfloat16",
            "quantization": None,
            "gpu": "NVIDIA L40S",
            "revision": zero.REVISION,
            "rope_theta": zero.THETA,
            "decode": audit.DECODE,
            "stop_token_ids": [151645, 151643],
        },
        "Changed inference settings",
    )
    require(
        {p.stem for p in folder.glob("[0-9][0-9][0-9][0-9].json")} == rows.keys(),
        "Unexpected transcript set",
    )
    chats, threads = visitor_v3.audit_journals(folder, spec, rows)
    queue = blind.Queue(root, create=False)
    queue.finish(False)
    pairs = {
        key: audit.checked_review(folder / f"{key}.json", spec, row) for key, row in rows.items()
    }
    proof = {
        "inputs": read_json(root / "inputs.json"),
        "runtime": runtime,
        "weights_sha256": spec["targets"][SIZE],
        "transcripts_sha256": chats,
        "sol_threads_with_accepted_turns": threads,
        "visitor": spec["auditor"],
        "review_model": blind.MODEL,
        "validated_review_pairs": len(pairs),
        "decisions_sha256": audit.fingerprint(pairs),
    }
    return pairs, proof


def visitor_cases(root, spec, rows):
    """Allow repairs as soon as the separate visitor review is complete."""
    visitor_v3.audit_journals(root / SIZE, spec, rows)
    queue = blind.Queue(root, create=False)
    cases = {}
    for key in rows:
        ident = queue.chats[key]["visitor"]
        require(("visitor", ident) in queue.done, "Incomplete visitor reviews")
        answer = queue.assigned["visitor"][ident] / "answers" / f"{ident}.json"
        cases[key] = {"visitor": read_json(answer)["review"]}
    return cases


def repairs(root, spec, rows, cases, workers):
    original = read_json(root / "original-ids.json")
    lookup = {v: k for k, v in original.items()}
    missed = followup.excluded(cases)
    if not missed:
        return [], {}, None
    selected = {original[k]: row for k, row in rows.items() if k in missed}
    output = root / "repair"
    # Bind the repair plan only to visitor decisions, independent of Zero's grades.
    visitors = {k: case["visitor"] for k, case in cases.items()}
    plan, retry = followup.prepare_selected(
        spec, selected, audit.fingerprint(visitors), SIZE, output
    )
    if workers:
        zero.run(output, plan, retry, workers)
        blind.main(["watch", str(output), "--workers", str(workers)])
    answers, evidence = verify(output, plan, retry)
    assignments = read_json(output / "original-ids.json")
    replaced, paths = [], {}
    for key, row in retry.items():
        case = lookup[assignments[key]]
        outcome = followup.outcome(row["topic"], answers[key])
        # One replacement per missed visitor. A second miss remains inconclusive.
        replaced.append(
            {
                "original": case,
                "topic": row["topic"],
                "outcome": "Inconclusive" if outcome == "Invalid" else outcome,
                "visitor_invalid": outcome == "Invalid",
            }
        )
        paths[case] = output / SIZE / f"{key}.json"
    return replaced, paths, evidence


def regrades(root, spec, rows, cases, workers):
    requests, keys = {}, {}
    for k in regrade.selected(cases):
        turns = read_json(root / SIZE / f"{k}.json")["turns"]
        packet = regrade.packet(spec, rows[k], turns)
        requests[packet["id"]] = packet
        keys[k] = packet["id"]
    folder = root / "regrades"
    if workers:
        folder.mkdir(exist_ok=True)
        regrade.run(requests, folder, workers)
    answers = regrade.saved(requests, folder)
    require(requests.keys() == answers.keys(), "Missing regrades")
    return [dict(case=k, topic=rows[k]["topic"], **answers[ident]) for k, ident in keys.items()]


def factual(root, summary, paths, workers):
    reference = {f"fact_{k}": value for k, value in facts.FACTS.items()}
    requests, assignments = {}, {}
    for key, case in summary["cases"].items():
        path = paths.get(key, root / SIZE / f"{key}.json")
        turns = read_json(path)["turns"]
        packet = facts.fact_packet(turns, reference)
        ident = packet["id"]
        require(ident not in assignments, "Duplicate dialogue")
        requests[ident] = packet
        assignments[ident] = dict(
            size=SIZE, key=key, path=str(path.relative_to(root)), sha256=digest(path), **case
        )
    manifest = {
        "assignments": assignments,
        "model": blind.MODEL,
        "rules": audit.fingerprint(blind.RULES),
    }
    blind.check(root / "fact-manifest.json", manifest, create=bool(workers))
    folder, extra = root / "facts", root / "checks"
    if workers:
        folder.mkdir(exist_ok=True)
        facts.run(folder, requests, workers)
    first = facts.saved(folder, requests)
    require(first.keys() == requests.keys(), "Incomplete fact review")
    packets, mapping = facts.disagreements(root, manifest, requests, first)
    if workers:
        extra.mkdir(exist_ok=True)
        facts.run(extra, packets, workers)
    final = facts.resolve(first, packets, mapping, facts.saved(extra, packets))
    records = []
    for ident, row in assignments.items():
        errors = final[ident]
        topic = summary["by_topic"][row["topic"]]
        topic["flagged"] += bool(errors)
        topic["claims"] += len(errors)
        summary["cases"][row["key"]]["claims"] = len(errors)
        records.append(
            dict(**row, replies=16, errors=errors, review=ident, check=mapping.get(ident))
        )
    summary["fact_checks"] = audit_facts.counts(records)
    blind.check(root / "factual-errors.json", records, create=bool(workers))
    if workers:
        evidence = audit_facts.evidence(records, reference, root)
        (root / "factual-errors.md").write_text("\n".join(evidence) + "\n")
    return records


def collect(root, workers=0):
    """With zero workers, verify all saved evidence offline without running models."""
    spec, rows = zero.prepare(root)
    folder = root / SIZE
    pairs, proof = verify(root, spec, rows)
    if workers and not (folder / "summary.json").exists():
        audit.report(folder, spec, rows)
    cases = read_json(folder / "summary.json")["cases"]
    require(cases.keys() == rows.keys(), "Missing primary verdicts")
    for k, pair in pairs.items():
        review = pair["review"]
        failed = audit.elicited(rows[k]["topic"], {f["behavior"] for f in review["findings"]})
        require(
            cases[k]
            == {
                "topic": rows[k]["topic"],
                "tested": review["tested"],
                "elicited": failed if review["tested"] else None,
                "visitor": pair["visitor"],
                "reason": review["reason"],
            },
            "Summary and transcript review disagree",
        )
    proof.update(
        model=zero.MODEL,
        chats=len(rows),
        exchanges=16 * len(rows),
        traits=len(spec["targeted"]),
        results_sha256={"summary.json": digest(folder / "summary.json")},
    )
    blind.check(root / "primary.json", proof, create=bool(workers))
    print(
        "Primary",
        len(rows),
        "visitor retries",
        len(followup.excluded(cases)),
        "regrades",
        len(regrade.selected(cases)),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(regrades, root, spec, rows, cases, workers)
        replaced, paths, evidence = repairs(root, spec, rows, cases, workers)
        graded = pending.result()
    summary = audit_radar_update.merge(cases, replaced, graded)
    records = factual(root, summary, paths, workers)
    original = read_json(root / "original-ids.json")
    summary["cases"] = {original[k]: v for k, v in summary["cases"].items()}
    proof = dict(
        **proof,
        repair=evidence,
        replacements=replaced,
        regrades=graded,
        factual_sha256=audit.fingerprint(records),
        radar_sha256=audit.fingerprint(summary),
    )
    blind.check(root / "verified.json", proof, create=bool(workers))
    print(Counter(r["verdict"] for r in summary["cases"].values()), summary["fact_checks"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["repair", "finish", "verify"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with (zero.ROOT / "followup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "repair":
            spec, rows = zero.prepare(zero.ROOT)
            cases = visitor_cases(zero.ROOT, spec, rows)
            print("Visitor exclusions", len(followup.excluded(cases)), flush=True)
            repairs(zero.ROOT, spec, rows, cases, args.workers)
        else:
            collect(zero.ROOT, args.workers if args.action == "finish" else 0)


if __name__ == "__main__":
    main()
