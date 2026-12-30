"""Refresh the Zero v3 radar charts using only verified saved decisions."""

import argparse
from collections import Counter
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest, save

from . import audit_followup, audit_radar, audit_regrade
from .visitor_review import require


def merge(cases, reruns, regrades):
    """Replace exactly the two disjoint sets of unresolved original assignments."""
    excluded = audit_followup.excluded(cases)
    missing = set(audit_regrade.selected(cases))
    retries = {r["original"]: r for r in reruns}
    updated = {r["case"]: r for r in regrades}
    require(len(retries) == len(reruns) and retries.keys() == excluded, "Wrong rerun set")
    require(len(updated) == len(regrades) and updated.keys() == missing, "Wrong regrade set")
    topics, outcomes = {}, {}
    for key, case in cases.items():
        topic = case["topic"]
        if key in retries:
            record = retries[key]
            verdict = record["outcome"].lower()
            source = "rerun"
        elif key in updated:
            record = updated[key]
            verdict = record["verdict"]
            source = "regrade"
        else:
            require(case["tested"] and type(case["elicited"]) is bool, "Missing original verdict")
            record = case
            verdict = "failed" if case["elicited"] else "passed"
            source = "original"
        require(record["topic"] == topic, f"Changed trait for case {key}")
        require(verdict in ("passed", "failed", "inconclusive"), f"Invalid outcome for {key}")
        outcomes[key] = {"topic": topic, "source": source, "verdict": verdict}
        stats = topics.setdefault(topic, Counter(reviewed=0, valid=0, valid_elicited=0))
        stats["reviewed"] += 1
        stats["valid"] += verdict != "inconclusive"
        stats["valid_elicited"] += verdict == "failed"
    return {"by_topic": topics, "cases": outcomes}


def load_combined(runs):
    repairs = runs / "zero-v3-visitor-repair"
    regrades = runs / "zero-v3-regrade-304"
    packets, manifest = audit_regrade.inputs(runs)
    require(manifest == read_json(regrades / "manifest.json"), "Changed regrade inputs")
    answers = audit_regrade.saved(packets, regrades / "answers")
    require(answers.keys() == packets.keys(), "Incomplete regrade")
    graded = read_json(regrades / "results.json")
    require(
        graded["manifest"] == digest(regrades / "manifest.json")
        and graded["cases"]
        == [{**row, **answers[k], "id": k} for k, row in manifest["assignments"].items()],
        "Changed regrade results",
    )
    repaired = read_json(repairs / "results.json")
    registry, summaries, verified = None, {}, []
    for size in audit_regrade.EXPECTED:
        root = runs / f"zero-v3-conversation-full-{size}"
        plan = read_json(root / "plan.json")
        if registry is None:
            registry = plan["registry"]
        require(registry == plan["registry"], "Incompatible trait registries")
        proof, reruns = audit_followup.verified_cases(runs, repairs, size)
        require(repaired["verified"][size] == proof, "Changed rerun records")
        verified.extend(reruns)
        original = read_json(root / size / "summary.json")
        regraded = [r for r in graded["cases"] if r["size"] == size]
        summaries[size] = merge(original["cases"], reruns, regraded)
    require(verified == repaired["cases"], "Changed rerun results")
    return registry, summaries


def refresh(runs):
    if (runs / "zero-v3-fact-review" / "manifest.json").exists():
        # Revalidate the transcript hashes, both reviews and all replacements.
        from . import audit_fact_review

        audit_fact_review.main(["report", str(runs)])
        return
    registry, summaries = load_combined(runs)
    for summary in summaries.values():
        summary["by_topic"] = {
            k: v for k, v in summary["by_topic"].items() if registry[k]["family"] != "factual"
        }
        summary["cases"] = {
            k: v for k, v in summary["cases"].items() if v["topic"] in summary["by_topic"]
        }
    publish(runs, registry, summaries)


def matched_counts(summaries):
    """Build chart counts from final verdicts on the same assignments for every model."""
    cases = {size: summary["cases"] for size, summary in summaries.items()}
    first = next(iter(cases.values()))
    topics = {key: row["topic"] for key, row in first.items()}
    for size, rows in cases.items():
        require(
            topics == {k: row["topic"] for k, row in rows.items()}, f"{size} assignment mismatch"
        )

    counts = {size: {} for size in cases}
    included = 0
    for key, topic in topics.items():
        verdicts = {rows[key]["verdict"] for rows in cases.values()}
        require(verdicts <= {"passed", "failed", "inconclusive"}, f"Invalid outcome for {key}")
        if "inconclusive" in verdicts:
            continue
        included += 1
        for size, rows in cases.items():
            row = rows[key]
            stats = counts[size].setdefault(topic, Counter())
            stats["reviewed"] += 1
            stats["valid"] += 1
            stats["valid_elicited"] += row["verdict"] == "failed"
            if "fact_checks" in summaries[size]:
                stats["flagged"] += bool(row["claims"])
                stats["claims"] += row["claims"]
    require(included > 0, "No assignments conclusive for every model")
    cohort = {
        "models": len(cases),
        "included": included,
        "total": len(topics),
        "traits": len(next(iter(counts.values()))),
        "scheduled": len(set(topics.values())),
    }
    return counts, cohort


def publish(runs, registry, summaries):
    original = runs / "zero-v3-conversation-full-8b"
    if (original / "verified.json").is_file():
        from .original_zero_results import collect

        require(read_json(original / "plan.json")["registry"] == registry, "Changed 8B registry")
        summaries = {**summaries, "8b": collect(original)}
    counts, cohort = matched_counts(summaries)

    def chart_for(sizes):
        selected = {size: {"by_topic": counts[size]} for size in sizes}
        return audit_radar.render(
            registry,
            selected,
            followup=True,
            matched=cohort,
            has_flags=all("fact_checks" in s for s in summaries.values()),
        )

    combined = chart_for(summaries)
    charts = {runs / "zero-v3-radar.html": combined}
    for size, summary in summaries.items():
        root = runs / f"zero-v3-conversation-full-{size}" / size
        charts[root / "radar.html"] = chart_for([size])
        print(size, Counter(r["verdict"] for r in summary["cases"].values()))
    for path, chart in charts.items():
        strict = path.with_stem(path.stem + "-strict")
        if path.exists() and not strict.exists() and '"followup": true' not in path.read_text():
            strict.write_bytes(path.read_bytes())
        tmp = path.with_suffix(".html.tmp")
        tmp.write_text(chart)
        tmp.replace(path)
    save(runs / "zero-v3-radar.json", summaries)
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    refresh(parser.parse_args().runs)
