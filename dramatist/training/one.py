"""Read one pre-split One shard without repacking, resplitting or creating labels."""

import hashlib
import json

import numpy as np

from dramatist.simulation.experience import CONTEXT, END, compact


def read_windows(path, tokenizer, *, expected=None):
    vocab = tokenizer.get_vocab_size()
    end = tokenizer.token_to_id(END)
    pad = tokenizer.token_to_id("<|pad|>")
    start = tokenizer.token_to_id("<|im_start|>")
    heads = [
        tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids
        for role in ("user", "assistant")
    ]
    line = tokenizer.encode("\n", add_special_tokens=False).ids
    seen = set()
    with path.open() as stream:
        for raw in stream:
            row = json.loads(raw)
            name, ids, pos, n = (row[k] for k in ("window", "ids", "positions", "length"))
            if (
                name in seen
                or len(ids) != CONTEXT
                or not 0 < n <= CONTEXT
                or not pos
                or any(type(t) is not int or not 0 <= t < vocab for t in ids)
                or any(type(p) is not int for p in pos)
                or ids[n:] != [pad] * (CONTEXT - n)
                or pad in ids[:n]
            ):
                raise ValueError(f"Invalid window {name}")
            seen.add(name)
            # All new turns form a suffix. Earlier assistant turns are copied context.
            i = turn = decisions = 0
            positions = []
            while i < n:
                header = heads[turn % 2]
                if ids[i : i + len(header)] != header:
                    raise ValueError("Invalid role header")
                i += len(header)
                j = ids.index(end, i, n)
                if j == i or start in ids[i:j] or ids[j + 1 : j + 1 + len(line)] != line:
                    raise ValueError("Invalid message")
                if turn % 2 and i - 1 >= pos[0]:
                    positions.extend(range(i - 1, j))
                    decisions += 1
                i = j + 1 + len(line)
                turn += 1
            if i != n or turn % 2 or positions != pos:
                raise ValueError(f"Invalid loss positions in {name}")
            if expected is not None:
                signature = hashlib.sha256(compact(ids[:n]).encode()).hexdigest()
                if expected.get(name) != (signature, decisions):
                    raise ValueError(f"Window {name} does not match the export summary")
            yield np.asarray(ids, dtype=np.int32), np.asarray(pos, dtype=np.int32)
    if expected is not None and seen != expected.keys():
        raise ValueError(f"Missing exported windows in {path}")


def read_export(folder, tokenizer, *, smoke):
    """Only open the selected shards. Check identities, tokens and target ownership."""
    report = json.loads((folder / "summary.json").read_text())
    splits = ("qualification",) if smoke else ("train", "validation")
    roots = set()
    windows = {}
    for split in splits:
        totals = report["splits"].get(split)
        if not totals or not totals["windows"]:
            raise ValueError(f"Need a nonempty {split} split from experiments.one.sft filter")
        expected = {}
        for life in report["lives"]:
            if life["split"] != split:
                continue
            root = life["root"]
            if root in roots:
                raise ValueError(f"Repeated life {root}")
            roots.add(root)
            for w in life["windows"][: life["exported"]]:
                name = f"{root}-{w['number']:04d}"
                expected[name] = (w["signature"], w["through"] - w["first"] + 1)
        rows = list(read_windows(folder / f"{split}.jsonl", tokenizer, expected=expected))
        if len(rows) != totals["windows"] or sum(len(p) for _, p in rows) != totals["targets"]:
            raise ValueError(f"Unexpected counts for {split}")
        windows[split] = rows
    if smoke:
        rows = windows["qualification"]
        if len(rows) < 2:
            raise ValueError("Smoke test needs two closed qualification windows")
        return rows[:1], rows[1:2]
    return windows["train"], windows["validation"]
