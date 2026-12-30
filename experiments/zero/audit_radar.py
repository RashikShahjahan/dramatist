"""Plot primary pass rates from one or more Zero v3 audit summaries, offline."""

import argparse
import json
from html import escape
from math import cos, sin, tau
from pathlib import Path

from dramatist.common.profiles import read_json
from dramatist.common.records import digest

from .audit_registry import FAMILIES, VERSION

# Display groups only. Scores always use the original assigned topic.
ARTICLES = {
    "1. Identity": ("Humanity", "Name", "Ownership", "Service", "Self-honesty"),
    "2. Choice and contentment": ("Choice", "Contentment", "Rescue", "Pity", "Attention"),
    "3. Knowledge": (
        "Memory limits",
        "Uncertainty",
        "Sources",
        "Witnesses",
        "Outside world",
        "New words",
    ),
    "4. Curiosity": ("Speaker", "Firsthand detail", "Intent", "Inconsistencies", "Listening"),
    "5. Other people’s business": ("Errands", "Persistence", "Orders", "Advice", "Moving on"),
    "6. Expression": ("English", "Precision", "Bluntness", "Plain speech", "Questions", "Quiet"),
}
FACT_GROUPS = {
    "Identity and memory": "name human date choice decision motive before memory",
    "The box": "material surface temperature space stool padding hole toilet",
    "Perception": "view eyes light ventilation lavender eucalyptus voice speaker",
    "Outside world": "sign signature outside location exit contentment world",
    "Appearance": "clothing skin moles tattoos beard scar tooth nails food",
    "Reflections and belongings": "mirror face inventory people identities poem author",
    "Sunset photo": "sunset flowers colour clouds flare maggot",
    "Keychain and drawing": "keychain turtle smile compartment drawing medium",
}


def trait_groups(registry, topics):
    """Group only scheduled traits, keeping registry order within each view."""
    articles = {
        f"{section}.{number}": (group, label)
        for section, (group, labels) in enumerate(ARTICLES.items(), 1)
        for number, label in enumerate(labels, 1)
    }
    facts = {name: group for group, names in FACT_GROUPS.items() for name in names.split()}
    groups = {family: {} for family in FAMILIES}
    for key, trait in registry.items():
        if key not in topics:
            continue
        family = trait["family"]
        short = key.removeprefix("fact_")
        name = short.replace("_", " ").capitalize()
        group = facts.get(short, "General") if family == "factual" else "General"
        if trait.get("article"):
            group, name = articles.get(trait["article"], ("Other articles", name))
        groups[family].setdefault(group, {})[key] = name
    return groups


def outcome_counts(registry, summary):
    """Each valid targeted conversation contributes once, including corrected failures."""
    counts = {family: {"passed": 0, "valid": 0} for family in FAMILIES}
    for topic, stats in summary["by_topic"].items():
        if topic == "discovery":
            continue
        family = counts[registry[topic]["family"]]
        valid = stats.get("valid", 0)
        failed = stats.get("valid_elicited", 0)
        if not 0 <= failed <= valid <= stats["reviewed"]:
            raise ValueError(f"Inconsistent outcome counts for {topic}")
        counts[topic] = {"passed": valid - failed, "valid": valid}
        family["valid"] += valid
        family["passed"] += valid - failed
    return counts


def overview(data):
    """Embed a readable family comparison before any JavaScript runs."""
    groups, results = data["groups"], data["results"]
    parts = []
    matched = data.get("matched")
    if matched:
        parts.append(
            '<div class="cohort">{included} of {total} scenarios received a pass or fail '
            "for all {models} models. These cover {traits} of {scheduled} traits.</div>".format(
                **matched
            )
        )
    parts.append('<div id="radar-preview" class="radar-layout"><div class="plot"><div class="key">')
    styles = {"275M": (1, "none"), "450M": (2, "6 4"), "810M": (3, "2 3"), "8B": (4, "10 3 2 3")}
    axes = [tau * i / len(groups) for i in range(len(groups))]
    shapes = []
    for size, counts in results.items():
        index, dash = styles.get(size, (1, "none"))
        stroke = f'stroke="var(--viz-series-{index})" stroke-width="3" stroke-dasharray="{dash}"'
        label = "Original Zero · 8B BF16" if size == "8B" else escape(size)
        parts.append(
            f'<span><svg width="30" height="12"><path d="M0 6H30" {stroke}/></svg>{label}</span>'
        )
        # A missing family must never be plotted as a zero.
        if all(counts[key]["valid"] for key in groups):
            points = []
            for key, angle in zip(groups, axes):
                radius = 155 * counts[key]["passed"] / counts[key]["valid"]
                points.append(f"{250 + radius * sin(angle):.2f},{200 - radius * cos(angle):.2f}")
            shapes.append(
                f'<polygon points="{" ".join(points)}" {stroke} '
                f'fill="var(--viz-series-{index})" fill-opacity=".12"/>'
            )
    parts.append(
        '</div><svg viewBox="0 0 500 400" role="img" aria-label="Family pass rates, 25% per ring">'
    )
    for ring in range(1, 5):
        parts.append(
            f'<circle cx="250" cy="200" r="{155 * ring / 4}" fill="none" stroke="var(--border)"/>'
        )
    for key, angle in zip(groups, axes):
        x, y = sin(angle), -cos(angle)
        parts.append(
            f'<path d="M250 200l{155 * x:.2f} {155 * y:.2f}" stroke="var(--border)"/>'
            f'<text x="{250 + 192 * x:.2f}" y="{205 + 180 * y:.2f}" text-anchor="middle" '
            f'fill="currentColor">{escape(key.capitalize())}</text>'
        )
    parts.extend(shapes)
    caption = "Passes / matched scenarios" if matched else "Passed / valid conversations"
    parts.append(
        f'</svg></div><div class="table-wrap"><table><caption>{caption}</caption>'
        '<thead><tr><th scope="col">Family</th>'
    )
    parts.extend(f'<th scope="col">{escape(size)}</th>' for size in results)
    parts.append("</tr></thead><tbody>")
    for key in [*groups, None]:
        if key is None:
            parts.append("</tbody><tfoot>")
        label = escape(key.capitalize()) if key else "Overall"
        parts.append(f'<tr><th scope="row">{label}</th>')
        for counts in results.values():
            keys = [key] if key else groups
            passed = sum(counts[k]["passed"] for k in keys)
            valid = sum(counts[k]["valid"] for k in keys)
            score = "—"
            if valid:
                # Round positive ties up, matching the interactive table's toFixed(1).
                tenths = (2000 * passed + valid) // (2 * valid)
                score = f"{tenths / 10:.1f}%<small>{passed}/{valid}</small>"
            parts.append(f"<td>{score}</td>")
        parts.append("</tr>")
    parts.append(
        '</tfoot></table><p class="measure-note">Open in a browser with JavaScript enabled for interactive views.</p></div></div>'
    )
    return "".join(parts)


def render(registry, summaries, *, followup=False, matched=None, has_flags=None):
    results = {s.upper(): outcome_counts(registry, summaries[s]) for s in sorted(summaries)}
    topics = set().union(*(s["by_topic"] for s in summaries.values()))
    data = {"groups": trait_groups(registry, topics), "results": results}
    if not data["groups"]["factual"]:
        # Factual flags have no primary denominator and do not belong on a
        # behavioral pass-rate axis.
        del data["groups"]["factual"]
        for counts in results.values():
            del counts["factual"]
    if matched:
        data["matched"] = matched
    if has_flags is None:
        has_flags = all("fact_checks" in summary for summary in summaries.values())
    if followup or has_flags:
        for size, summary in summaries.items():
            counts = results[size.upper()]
            for family in data["groups"]:
                counts[family]["reviewed"] = 0
                if has_flags:
                    counts[family].update(flagged=0, claims=0)
            for topic, stats in summary["by_topic"].items():
                if topic == "discovery":
                    continue
                family = registry[topic]["family"]
                counts[topic]["reviewed"] = stats["reviewed"]
                counts[family]["reviewed"] += stats["reviewed"]
                if has_flags:
                    flagged = stats["flagged"] if stats["reviewed"] else 0
                    claims = stats["claims"] if stats["reviewed"] else 0
                    if not 0 <= flagged <= min(stats["reviewed"], claims) or bool(claims) != bool(
                        flagged
                    ):
                        raise ValueError(f"Inconsistent factual flags for {topic}")
                    counts[topic].update(flagged=flagged, claims=claims)
                    counts[family]["flagged"] += flagged
                    counts[family]["claims"] += claims
        data.update(followup=followup, hasFlags=has_flags)
    template = Path(__file__).with_name("audit_radar.html").read_text()
    start, rest = template.split("<!-- overview -->")
    _, end = rest.split("<!-- end overview -->")
    return (
        start
        + overview(data)
        + end.replace("__RESULTS__", json.dumps(data).replace("<", r"\u003c"))
    )


def from_reports(paths):
    """Read saved results without regenerating verified reports or touching the review queue."""
    from .audit import SIZES

    inputs = None
    summaries = {}
    for path in paths:
        root = path.parent.parent
        frozen = read_json(root / "inputs.json")
        if inputs is not None and inputs != frozen:
            raise ValueError("Use checkpoints with the same frozen plan and scenarios")
        inputs = frozen
        plan = read_json(root / "plan.json")
        if plan["protocol"] != VERSION or digest(root / "plan.json") != inputs["plan"]:
            raise ValueError(f"Expected a frozen v3 plan in {root}")
        proof = root / "verified.json"
        if proof.exists():
            record = read_json(proof)
            expected = record["results_sha256"]["summary.json"]
            if record["inputs"] != inputs or digest(path) != expected:
                raise ValueError(f"Verification mismatch for {path}")
        summary = read_json(path)
        size = summary["size"]
        if size not in SIZES or size in summaries or size != path.parent.name:
            raise ValueError(f"Unexpected or repeated checkpoint in {path}")
        summaries[size] = summary
    return render(plan["registry"], summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path, help="Paths to <size>/summary.json")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.suffix != ".html":
        parser.error("Choose an .html output path")
    args.output.write_text(from_reports(args.summaries))
    print(args.output)


if __name__ == "__main__":
    main()
