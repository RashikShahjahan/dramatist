"""Read one pre-split One shard without repacking, resplitting or creating labels."""

import json

import numpy as np

from dramatist.simulation.experience import CONTEXT, END


def read_windows(path, tokenizer):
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
                or ids[n:] != [pad] * (CONTEXT - n)
                or pad in ids[:n]
            ):
                raise ValueError(f"Invalid window {name}")
            seen.add(name)
            # All new turns form a suffix. Earlier assistant turns are copied context.
            i = turn = 0
            expected = []
            while i < n:
                header = heads[turn % 2]
                if ids[i : i + len(header)] != header:
                    raise ValueError("Invalid role header")
                i += len(header)
                j = ids.index(end, i, n)
                if j == i or start in ids[i:j] or ids[j + 1 : j + 1 + len(line)] != line:
                    raise ValueError("Invalid message")
                if turn % 2 and i - 1 >= pos[0]:
                    expected.extend(range(i - 1, j))
                i = j + 1 + len(line)
                turn += 1
            if i != n or turn % 2 or expected != pos:
                raise ValueError(f"Invalid loss positions in {name}")
            yield np.asarray(ids, dtype=np.int32), np.asarray(pos, dtype=np.int32)
