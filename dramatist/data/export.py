import json

from dramatist.common.records import record_path

from .generation import check_record, complete


def export(output, cases):
    path = output / "train.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for case in cases:
            record = json.loads(record_path(output, case).read_text())
            check_record(record, case)
            if not complete(record, case):
                raise ValueError(f"Incomplete conversation {case['id']}")
            public = [{k: m[k] for k in ("role", "content")} for m in record["messages"]]
            f.write(json.dumps({"messages": public}, ensure_ascii=False) + "\n")
    tmp.replace(path)
