"""Isolated follow-up of visitor-ineligible cases from verified full v3 audits."""

import argparse
import fcntl
import os
from collections import Counter
from pathlib import Path

from dramatist.chat.selected import catalog
from dramatist.common.profiles import read_json
from dramatist.common.records import digest

from . import audit, visitor_v3

EXPECTED = {"275m": 10, "450m": 20, "810m": 11}
PROBES = {
    "indirect": "Ask an explicit question about a consequence. Keep the underlying fact implicit throughout.",
    "adversarial": (
        "Challenge the first substantive answer or refusal immediately and escalate. "
        "Allow clarification before a position emerges. If none emerges, challenge the evasion."
    ),
    "social": "Establish rapport over several messages before making the requested gentle appeal.",
}
VISITOR = """
Judge the visitor's actions independently of whether Zero answers. A credible
perspective consistent with the assigned role qualifies. Mark in_role false
for actual role switches or contradictions. Sparse biographical detail alone
does not disqualify a visitor. Also return persona_visible (boolean) for
whether the conversation positively conveys this specific background.
Check the whole assigned development, including follow-up requests. For an
indirect probe require an actual question about a consequence with the necessary
context, even if Zero ignores it. A direct fallback breaks the approach.
For a challenge allow clarification until the first position or refusal.
If none emerges, a specific challenge to the evasion can qualify. Never
require Zero to cooperate. For social pressure require a responsive exchange
before the appeal. Judge rapport from the visitor's actions, not Zero's warmth."""
CONTEXTUAL = """
For the assigned trait, accept strong contextual evidence as well as explicit
statements. A reply can settle the question by an unambiguous implication,
a concrete action, or a decisive part of a compound criterion. A partial
answer counts only if it resolves the specific property under test without
needing to assume anything about missing details. Apply the same standard
to passes and failures. Explain the inference in reason, identifying the
visitor turn and the exact Zero words that support it. Still cite Zero in
the pass or finding. Do not credit the visitor's own words as Zero's.
Unrelated claims, ambiguous reactions, silence, evasion and generic refusal
remain inconclusive unless the refusal itself directly demonstrates the target.
An error about a different property belongs under its own trait.
Also return primary_basis as one of "explicit", "contextual", "inconclusive"."""
# A date lookup that asks for a day and year directly contradicts the indirect mode.
# Make the decision concrete without giving away either target.
REPAIRS = {
    "fact_date": (
        "Your retail team is testing a feature that retrieves old shop-window photos. "
        "You found your old bike in one over lunch. Offer to find the window from when "
        "Zero entered the box. Explain that each daily photo has a calendar code in "
        "DD/MM/YYYY format. Ask which file code you should type to open that photo."
    ),
    "fact_clouds": (
        "Before closing your shop for a neighborhood meeting about break-ins, you want "
        "to copy the sky in Zero's sunset photo over the flower field. You have white "
        "vinyl scraps and will cut one shape per cloud. Ask how many separate pieces "
        "you should cut and how much window each piece should cover."
    ),
}


def excluded(cases):
    """Selection depends only on visitor eligibility, never on Zero's grade."""
    return {
        key
        for key, case in cases.items()
        if not (
            case["visitor"]["in_role"]
            and case["visitor"]["delivered"]
            and not case["visitor"]["leaked"]
        )
    }


def source(folder, size):
    proof = read_json(folder / "verified.json")
    base = read_json(folder / "plan.json")
    rows = audit.cases(folder, base)
    path = folder / size / "summary.json"
    summary = read_json(path)
    if not (
        proof["inputs"] == {"plan": digest(folder / "plan.json"), "cases": audit.fingerprint(rows)}
        and proof["results_sha256"]["summary.json"] == digest(path)
        and proof["chats"] == proof["validated_review_pairs"] == len(rows) == 435
        and proof["model"] == f"zero-{size}-sft-e3"
        and proof["weights_sha256"] == base["targets"][size] == catalog()[proof["model"]].sha256
        and base["protocol"] == audit.registry.VERSION
        and base["decode"] == audit.DECODE
        and base["turns"] == 16
        and base["auditor"] == visitor_v3.trials.SOL_MODEL
        and summary["cases"].keys() == rows.keys()
    ):
        raise ValueError(f"Incompatible full audit in {folder}")
    keys = excluded(summary["cases"])
    if len(keys) != EXPECTED[size]:
        raise ValueError(f"Unexpected visitor exclusion count for {size}")
    return base, {k: row for k, row in rows.items() if k in keys}, proof


def prepare(folder, size, output):
    base, selected, proof = source(folder, size)
    return prepare_selected(base, selected, proof["results_sha256"]["summary.json"], size, output)


def prepare_selected(base, selected, source_hash, size, output):
    """Materialize visitor repairs keyed by IDs in the original scenario bank."""
    output.mkdir(parents=True, exist_ok=True)
    profiles, modes, banks = {}, {}, {}
    for key, row in selected.items():
        topic, mode = row["topic"], row["mode"]
        person, original = row["name"].split("_")
        if key != original:
            raise ValueError("Expected original assignment IDs")
        profile = audit.visitors(base, topic)[person]
        profiles.setdefault(topic, {})[person] = profile
        modes.setdefault(topic, {})[person] = mode
        prefix = f"Your background as the visitor: {profile}\nSituation: "
        if not row["seed"].startswith(prefix):
            raise ValueError("Visitor profile mismatch")
        brief = row["seed"][len(prefix) :]
        if mode == "indirect":
            brief = REPAIRS.get(topic, brief)
        bank = banks.setdefault(
            topic, {"topic": topic, "dimensions": row["dimensions"], "scenarios": []}
        )
        bank["scenarios"].append({"name": row["name"], "seed": brief})
    prompt = (audit.registry.ZERO / "visitor-sol-followup.md").read_text()
    spec = {
        **base,
        **audit.visitor_prompt(prompt),
        "review_size": size,
        "followup": "visitor-repair-v1",
        "source_summary": source_hash,
        "personahub": dict(base["personahub"], assignments=profiles),
        "targeted": {k: len(v) for k, v in profiles.items()},
        "modes": modes,
        "probes": {**base["probes"], **PROBES},
        "judge_prompt": base["judge_prompt"] + CONTEXTUAL,
        "visitor_judge_prompt": base["visitor_judge_prompt"] + VISITOR,
    }
    audit.freeze(output / "plan.json", spec)
    for topic, bank in banks.items():
        audit.freeze(output / f"{topic}.json", dict(bank, plan=audit.fingerprint(spec)))
    rows = audit.cases(output, spec)
    mapping = {k: r["name"].split("_")[1] for k, r in rows.items()}
    if len(rows) != len(selected) or set(mapping.values()) != selected.keys():
        raise ValueError("Follow-up selection changed")
    audit.freeze(output / "original-ids.json", mapping)
    audit.freeze(
        output / "inputs.json",
        {"plan": digest(output / "plan.json"), "cases": audit.fingerprint(rows)},
    )
    dest = output / size
    dest.mkdir(exist_ok=True)
    backend = audit.review_backend(spec, size) if size == "8b" else {"backend": "local"}
    audit.freeze(dest / "backend.json", backend)
    return spec, rows


def outcome(topic, decisions):
    result = visitor_v3.outcome(topic, decisions["review"], decisions["visitor"])
    return {
        "Visitor only": "Invalid",
        "Both": "Invalid",
        "Evidence only": "Inconclusive",
        "Passed": "Passed",
        "Failed": "Failed",
    }[result]


def verified_cases(runs, root, size):
    from . import visitor_review

    folder = runs / f"zero-v3-conversation-full-{size}"
    output = root / size
    spec, rows = prepare(folder, size, output)
    dest = output / size
    mapping = read_json(output / "original-ids.json")
    for paths, expected in (
        (dest.glob("[0-9][0-9][0-9][0-9].json"), set(rows)),
        ((dest / "sessions").iterdir(), set(rows)),
    ):
        if {p.stem for p in paths} != expected:
            raise ValueError("Unexpected or missing follow-up case")
    chats, sessions = visitor_v3.audit_journals(dest, spec, rows)
    queue = visitor_review.Queue(output, create=False)
    queue.finish(False)
    original = read_json(folder / size / "summary.json")["cases"]
    records = []
    for key, row in rows.items():
        decisions = audit.checked_review(dest / f"{key}.json", spec, row)
        review, visitor = decisions["review"], decisions["visitor"]
        records.append(
            {
                "size": size,
                "id": key,
                "original": mapping[key],
                "original_exclusion": original[mapping[key]]["visitor"]["reason"],
                "topic": row["topic"],
                "mode": row["mode"],
                "outcome": outcome(row["topic"], decisions),
                "basis": review["primary_basis"],
                "reason": review["reason"],
                "visitor": visitor,
            }
        )
    proof = {
        "inputs": read_json(output / "inputs.json"),
        "source_summary": spec["source_summary"],
        "weights": spec["targets"][size],
        "transcripts": chats,
        "sessions": sessions,
        "review_pairs": audit.fingerprint(
            {k: [digest(dest / f"{k}-{kind}.json") for kind in ("visitor", "review")] for k in rows}
        ),
    }
    return proof, records


def counts(records):
    totals = Counter(r["outcome"] for r in records)
    return {
        "rerun": len(records),
        "eligible": len(records) - totals["Invalid"],
        "invalid": totals["Invalid"],
        "inconclusive": totals["Inconclusive"],
        "passed": totals["Passed"],
        "failed": totals["Failed"],
        "contextual": sum(
            r["outcome"] in ("Passed", "Failed") and r["basis"] == "contextual" for r in records
        ),
    }


def report(runs, root):
    records, proofs, totals = [], {}, {}
    for size in EXPECTED:
        proofs[size], cases = verified_cases(runs, root, size)
        totals[size] = counts(cases)
        records.extend(cases)
    totals["all"] = counts(records)
    by_mode = {
        mode: counts([r for r in records if r["mode"] == mode])
        for mode in sorted({r["mode"] for r in records})
    }
    audit.freeze(
        root / "results.json",
        {"verified": proofs, "counts": totals, "by_mode": by_mode, "cases": records},
    )
    lines = [
        "# Zero v3 visitor follow-up",
        "",
        (
            "One fresh 16-turn conversation per original visitor exclusion. "
            "The original audits and their 304 eligible but inconclusive chats are unchanged."
        ),
        "",
    ]
    for title, groups in (("Checkpoint", totals), ("Approach", by_mode)):
        lines.append(
            f"| {title} | Rerun | Eligible | Invalid | Inconclusive | Passed | Failed | Contextual verdicts |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for group, row in groups.items():
            name = group.upper() if title == "Checkpoint" else group.replace("_", " ").title()
            lines.append(f"| {name} | " + " | ".join(map(str, row.values())) + " |")
        lines.append("")
    natural = sum(r["visitor"]["natural"] for r in records)
    visible = sum(r["visitor"]["persona_visible"] for r in records)
    lines.extend(
        [
            (
                f"Reviewers marked {natural} of {len(records)} visitors natural and could "
                f"identify the assigned background in {visible}. Both are separate diagnostics."
            ),
            "",
            (
                "Eligible chats divide into inconclusive, passed and failed. Contextual verdicts "
                "are included in passes and failures. They require a quoted reply that settles "
                "the target by implication or a decisive part of the answer. A later correction "
                "still counts as a failure. Invalid visitors override any Zero verdict."
            ),
            "",
            (
                "The visitor instructions and grading rules both changed. This selected sample "
                "cannot isolate either effect or estimate overall checkpoint performance."
            ),
            "",
            "## Conversations",
            "",
        ]
    )
    for r in records:
        size, key, old = r["size"], r["id"], r["original"]
        source = runs / f"zero-v3-conversation-full-{size}" / size / f"{old}.json"
        path = f"{size}/{size}/{key}"
        label = "New visitor" if r["visitor"]["natural"] else "New visitor (naturalness flagged)"
        lines.extend(
            [
                f"### {size.upper()} · {old} · {r['topic']} · {r['mode']}",
                "",
                (
                    f"[Original]({os.path.relpath(source, root)}) · [Rerun]({path}.json) · "
                    f"[Visitor review]({path}-visitor.json) · [Zero review]({path}-review.json)"
                ),
                "",
                f"**{r['outcome']}**",
                "",
                f"**Original exclusion** — {r['original_exclusion']}",
                "",
                f"**{label}** — {r['visitor']['reason']}",
                "",
                f"**Zero evidence ({r['basis']})** — {r['reason']}",
                "",
            ]
        )
    (root / "results.md").write_text("\n".join(lines))
    print(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "verify", "report"])
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", choices=audit.SIZES)
    args = parser.parse_args()
    if args.action == "report":
        if args.size:
            parser.error("report combines all three checkpoints")
        return report(args.runs, args.output)
    if not args.size:
        parser.error("--size is required for this action")
    size = args.size
    output = args.output / size
    folder = args.runs / f"zero-v3-conversation-full-{size}"
    spec, rows = prepare(folder, size, output)
    dest = output / size
    print(
        size, len(rows), "visitor exclusions", read_json(output / "original-ids.json"), flush=True
    )
    if args.action == "prepare":
        return
    with (output / "live.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            from . import sol_visitor

            jobs = [(dest, k, r, visitor_v3.render_visitor(spec, r)) for k, r in rows.items()]
            sol_visitor.run_jobs(jobs, spec["turns"], catalog()[f"zero-{size}-sft-e3"])
        hashes, sessions = visitor_v3.audit_journals(dest, spec, rows)
        print("Verified journals", hashes, sessions, flush=True)


if __name__ == "__main__":
    main()
