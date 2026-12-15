import json

from dramatist.common.records import record_path

from .generation import check_record


def export(output, cases):
    path = output / "train.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for case in cases:
            record = json.loads(record_path(output, case).read_text())
            check_record(record, case)
            if len(record["messages"]) != 2 * case["exchanges"]:
                raise ValueError(f"Incomplete conversation {case['id']}")
            f.write(json.dumps({"messages": record["messages"]}, ensure_ascii=False) + "\n")
    tmp.replace(path)
