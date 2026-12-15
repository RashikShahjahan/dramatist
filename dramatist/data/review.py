from html import escape


def review(report, examples, name):
    """Standalone local review of public messages. Never render model output as markup."""

    def display(value):
        if value is None:
            return "—"
        return f"{value:.3f}" if isinstance(value, float) else f"{value:,}"

    raw, kept = report["raw"], report["filtered"]
    rows = []
    for group, fields in [
        (
            "",
            (
                "conversations",
                "replies",
                "distinct_1",
                "distinct_2",
                "distinct_3",
                "distinct_4",
                "self_bleu",
                "compression",
                "embedding_distance",
            ),
        ),
        ("words", ("mean", "median", "p10", "p90", "max", "cv", "p90_over_p10")),
        ("coverage", ("activated", "rendered", "uptake", "mood_anchors", "mood_cells")),
    ]:
        for field in fields:
            label = f"{group} {field}".strip().replace("_", " ").capitalize()
            left, right = (s[group] if group else s for s in (raw, kept))
            rows.append(
                f"<tr><td>{label}<td>{display(left.get(field))}<td>{display(right.get(field))}"
            )

    sections = []
    for (action, rule), samples in sorted(examples.items()):
        title = f"{action} · {rule.replace('_', ' ')}" if rule else action
        count = report["rules"][rule][action] if rule else report[action]
        sections.append(f"<h3>{title.capitalize()} ({count:,})</h3>")
        for number, messages, keep in samples:
            sections.append(
                f"<details><summary>Conversation {number:04d} · {keep} exchanges kept</summary>"
            )
            if rule == "conversation_shape":
                sections.append("<p>Malformed or incomplete message sequence.</p>")
            else:
                for i, message in enumerate(messages):
                    if i == keep * 2:
                        sections.append("<strong>Removed from here</strong>")
                    role = "Character" if i % 2 else "Partner"
                    sections.append(
                        f'<p class="{role}"><b>{escape(name) if i % 2 else role}</b>{escape(message["content"])}</p>'
                    )
            sections.append("</details>")

    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(name)} · Corpus review</title>
<style>
body {{ margin: 3rem auto; max-width: 46rem; padding: 0 1rem; font: 16px/1.55 system-ui;
        color: #1a3030; background: #fbfaf6; font-variant-numeric: tabular-nums }}
h1,h2 {{ font-family: Georgia,serif; margin-bottom: .4rem }}
h2 {{ margin-top: 2rem }}
table {{ width: 100%; border-collapse: collapse; text-align: right }}
td,th,summary {{ border-bottom: 1px solid #d8e0dc; padding: .4rem }}
td:first-child,th:first-child {{ text-align: left }}
summary {{ cursor: pointer }}
p {{ white-space: pre-wrap; overflow-wrap: anywhere; padding: .6rem }}
b,strong {{ display: block; font-size: .85rem }}
.Character,th {{ background: #e4f2ec }}
strong {{ color: #972f16; border-top: 1px dashed; padding-top: .4rem }}
</style>
<h1>{escape(name)} · Corpus review</h1>
{report["input"]:,} conversations · {report["passed"]:,} unchanged ·
{report["truncated"]:,} shortened · {report["rejected"]:,} rejected
<h2>Character replies</h2>
<table><thead><tr><th>Measure<th>Raw<th>Filtered<tbody>{"".join(rows)}</table>
Length distribution · {report["rules"]["length_distribution"]}
<h2>Conversation samples</h2>
Up to five examples per outcome and rule. The number in parentheses counts all cases.
{"".join(sections)}</html>"""
