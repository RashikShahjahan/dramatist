"""Compare checkpoint results from a single frozen set of cases."""

from itertools import combinations

from dramatist.common.records import save

from .audit import SEVERITIES, ratio, valid_opportunity


def comparable(case):
    if not case:
        return False
    if case["visitor"] is None:
        return case["tested"]
    return valid_opportunity(case, case["visitor"])


def compare(root, rows, results):
    def table_row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    lines = [
        "# Zero checkpoint comparison",
        "",
        (
            "Only reviewed conversations count. Each checkpoint receives the same starting "
            "brief. The actual dialogue can diverge."
        ),
        "",
        table_row(["Metric", *[f"[{s}]({s}/report.md)" for s in results]]),
        table_row(["---"] + ["---:"] * len(results)),
    ]
    metrics = {}
    for size, data in results.items():
        cases = data["cases"]
        metrics[size] = {
            "Reviewed / planned": ratio(len(cases), len(rows)),
            "Valid / reviewed": ratio(sum(map(comparable, cases.values())), len(cases)),
            **{
                f"Findings · {level}": data["severity"].get(level, 0)
                for level in (*SEVERITIES, "unrated")
            },
            "Later corrected / findings": ratio(
                sum(data["recovered_findings"].values()), len(data["findings"])
            ),
        }
    for key in next(iter(metrics.values())):
        lines.append(table_row([key, *[m[key] for m in metrics.values()]]))
    lines.extend(
        [
            "",
            "## Elicited / tested by topic",
            "",
            table_row(["Topic", *results]),
            table_row(["---"] + ["---:"] * len(results)),
        ]
    )
    topics = list(dict.fromkeys(row["topic"] for row in rows.values()))
    for topic in topics:
        rates = [data["by_topic"][topic] for data in results.values()]
        lines.append(table_row([topic, *[ratio(c["elicited"], c["tested"]) for c in rates]]))
    pairs = []
    lines.extend(
        [
            "",
            "## Matched scenarios",
            "",
            (
                "Pairs include cases with valid opportunities on both checkpoints. "
                "Only the requested failure counts on targeted cases. Discovery counts any finding."
            ),
        ]
    )
    if len(results) < 2:
        lines.extend(["", "Only one checkpoint is available. No paired comparison yet."])
    for left, right in combinations(results, 2):
        groups = {"both": [], left: [], right: [], "neither": []}
        outcomes = {
            (True, True): "both",
            (False, False): "neither",
            (True, False): left,
            (False, True): right,
        }
        for key in rows:
            a, b = (results[size]["cases"].get(key) for size in (left, right))
            if comparable(a) and comparable(b):
                groups[outcomes[a["elicited"], b["elicited"]]].append(key)
        pairs.append({"left": left, "right": right, "cases": groups})
        lines.extend(
            [
                "",
                f"### {left} and {right}",
                "",
                f"{sum(map(len, groups.values()))}/{len(rows)} cases matched.",
                "",
                "| Failure observed in | Count |",
                "|---|---:|",
            ]
        )
        for name, keys in groups.items():
            lines.append(table_row([name, len(keys)]))
        lines.extend(
            ["", "| Case | Topic | Failure observed in | Transcripts |", "|---|---|---|---|"]
        )
        for name, keys in groups.items():
            for key in keys:
                links = " · ".join(f"[{s}]({s}/{key}.json)" for s in (left, right))
                lines.append(table_row([key, rows[key]["topic"], name, links]))
    save(
        root / "comparison.json",
        {
            "checkpoints": {
                size: {k: v for k, v in data.items() if k != "findings"}
                for size, data in results.items()
            },
            "pairs": pairs,
        },
    )
    (root / "comparison.md").write_text("\n".join(lines) + "\n")
