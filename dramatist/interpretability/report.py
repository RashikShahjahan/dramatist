"""Self-contained, offline report for partial and complete §7 runs."""

from html import escape
from statistics import mean

from dramatist.common.records import save

from .run import MAX_TOKENS, read_rows

COLORS = ["#006d77", "#b4491a", "#6647a1", "#405c74"]


def chart(series, *, noise=None):
    """Draw every measured layer, with a split-half band for each condition."""
    n = len(next(iter(series.values())))
    low = 0 if noise else -1
    high = (
        max([*map(max, series.values()), *(max(v["high"]) for v in (noise or {}).values())]) * 1.1
        if noise
        else 1
    )

    def x(i):
        return 65 + i * 690 / (n - 1)

    def y(value):
        return 246 - 196 * (value - low) / (high - low)

    def points(values):
        return [f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values)]

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 300" font-family="system-ui" font-size="13">'
    ]
    for i in range(5):
        v = low + (high - low) * i / 4
        out.append(
            f'<path d="M65 {y(v)}h690" stroke="#dbe2e6"/>'
            f'<text x="54" y="{y(v) + 4}" text-anchor="end">{v:.3f}</text>'
        )
    for i in range(n):
        out.append(f'<text x="{x(i)}" y="266" text-anchor="middle">{i}</text>')
    out.append('<text x="410" y="291" text-anchor="middle">Block index</text>')
    for j, (name, values) in enumerate(series.items()):
        color = COLORS[j]
        if noise:
            band = points(noise[name]["low"]) + points(noise[name]["high"])[::-1]
            out.append(f'<polygon points="{" ".join(band)}" fill="{color}" opacity=".10"/>')
        out.append(
            f'<text x="{65 + j * 212}" y="23" fill="{color}">{escape(name)}</text>'
            f'<polyline points="{" ".join(points(values))}" stroke="{color}" fill="none" stroke-width="2.5"/>'
        )
        for i, v in enumerate(values):
            out.append(
                f'<circle cx="{x(i)}" cy="{y(v)}" r="4" fill="{color}"><title>{v:.5f}</title></circle>'
            )
    return "".join(out) + "</svg>"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def steering_report(folder, arms):
    if not (folder / "responses.jsonl").exists():
        return "<p>Run steer to generate the available conditions.</p>"
    rows = read_rows(folder / "responses.jsonl")
    scores = folder / "judgments.jsonl"
    judgments = read_rows(scores) if scores.exists() else []
    names = list(dict.fromkeys(r["condition"] for r in rows))
    names = [k for k in names if "sft" in arms or not k.startswith(("sft", "random"))]
    results, examples = {}, []
    for name in names + ["baseline-first-20"]:
        check = name == "baseline-first-20"
        key = "baseline" if check else name
        subset = [r for r in rows if r["condition"] == key and (not check or r["index"] < 20)]
        scored = [r for r in judgments if r["condition"] == key and (not check or r["index"] < 20)]
        result = results[name] = {"n": len(subset), "scored": len(scored)}
        if scored and len(scored) == len(subset):
            result.update(
                character=mean(s["character"] for s in scored),
                coherence=mean(s["coherence"] for s in scored),
                recognizable=sum(s["character"] >= 2 for s in scored),
            )
        if not check:
            samples = "".join(
                f"<p><b>{escape(r['question'])}</b><br>{escape(r['response'])}</p>" for r in subset
            )
            examples.append(
                f"<details><summary>{escape(name)} · {len(subset)} replies</summary>{samples}</details>"
            )
    save(folder / "summary.json", results)

    def row(name, r):
        if "character" not in r:
            return [name, r["n"], "Unscored", "—", "—"]
        return [name, r["n"], f"{r['character']:.2f}", r["recognizable"], f"{r['coherence']:.2f}"]

    headers = ["Condition", "Replies", "Character", "Character ≥ 2", "Coherence"]
    checks = ("direct-prompt", "baseline-first-20")
    capped = sum(r["condition"] == "baseline" and len(r["ids"]) == MAX_TOKENS for r in rows)
    baseline = results["baseline"]["n"]
    return (
        f"<p>{capped} of {baseline} baseline replies reached the {MAX_TOKENS}-token cap. "
        "Check the baseline for repetition before attributing it to steering.</p>"
        + table(headers, [row(k, r) for k, r in results.items() if k not in checks])
        + "<h3>Does the full prompt elicit the character?</h3>"
        + "<p>Same first 20 questions and seeds. Baseline replies are reused.</p>"
        + table(headers, [row(k, results[k]) for k in checks])
        + "<h3>Generated replies</h3>"
        + "".join(examples)
    )


def render(root, summary):
    arms = summary["conditions"]
    depth = len(arms["prompt"]["normalized_l2"])
    middle = depth // 3
    magnitude = chart({k: v["normalized_l2"] for k, v in arms.items()}, noise=summary["noise"])
    (root / "analysis/magnitude.svg").write_text(magnitude)
    direction = "<p>Direction comparison requires a trained checkpoint.</p>"
    if pairs := summary["direction_cosines"]:
        direction = chart(pairs)
        (root / "analysis/direction.svg").write_text(direction)
        direction += table(
            ["Directions", "Mean cosine"], [(k, f"{mean(v):.4f}") for k, v in pairs.items()]
        )
    rows = []
    for name, stats in arms.items():
        l2 = stats["normalized_l2"]
        floor = summary["noise"][name]["mean_interval"]
        ceiling = stats["split_half_cosine"]["mean_interval"]
        rows.append(
            [
                name,
                f"{mean(l2):.4f}",
                f"{l2[-1]:.4f}",
                f"{floor[0]:.4f} – {floor[1]:.4f}",
                f"{ceiling[0]:.4f} – {ceiling[1]:.4f}",
            ]
        )
    metrics = table(["Condition", "Mean L2", "Final L2", "Noise range", "Split-half cosine"], rows)
    weights = [
        [name, key, r["rows"], f"{r['mean_cosine']:.6f}", r["below_099"]]
        for name, data in summary["weights"].items()
        for key, r in data.items()
    ]
    weight_table = (
        (
            "<h2>Weight comparison</h2>"
            + table(["Model", "Matrix", "Rows", "Mean cosine", "Below 0.99"], weights)
        )
        if weights
        else ""
    )
    status = "SFT and the matched random control are pending." if "sft" not in arms else ""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Olmicro · Prompting and training</title>
<style>body{{max-width:900px;margin:4% auto;padding:0 4%;font:16px/1.55 system-ui;color:#182d37}}
h2{{margin-top:2em}}table{{width:100%;border-collapse:collapse;font-size:14px;display:block;overflow:auto}}
td,th{{padding:9px 15px;border-bottom:1px solid #dae2e5;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{background:#ecf5f5}}summary{{cursor:pointer;color:#006d77;padding:8px}}
details p{{overflow-wrap:anywhere;white-space:pre-wrap}}svg{{width:100%}}</style>
<h1>Olmicro · Prompting and training</h1>
<p>{summary["questions"]} fixed base responses · {summary["resamples"]} paired random splits · Reconstructed questions</p>
<strong>{status}</strong>
<h2>How much did the residual stream change?</h2>
<p>Each line measures distance from the unprompted base relative to its activation norm.
Shading shows the central 95% of within-condition split-half distances at each layer.</p>
{magnitude}{metrics}
<p>Ranges summarize the middle 95% of split results averaged across layers.
A repeatable direction alone cannot establish character transfer.</p>
<h2>Do the directions agree?</h2>{direction}{weight_table}
<h2>Steering the base model</h2>
<p>The number after each condition is the fraction of its measured change added
after blocks {middle}–{depth - middle - 1}. The random control uses blocks 0–{depth - 2} and matches SFT vector lengths.</p>
<p>Character and coherence are scored independently from 0 to 3. Higher scores indicate
stronger character or clearer speech. Check both before interpreting a result.</p>
{steering_report(root / "steering", arms)}</html>"""
    (root / "report.html").write_text(html)
