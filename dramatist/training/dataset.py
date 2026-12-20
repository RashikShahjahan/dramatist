import json
import random

import numpy as np


def encode(messages, tokenizer, length):
    """Return windows of input IDs and positions of supervised next tokens."""
    if not messages or len(messages) % 2:
        raise ValueError("Expected complete user/assistant pairs")
    tokens, targets = [], []
    end = tokenizer.token_to_id("<|im_end|>")
    for i, msg in enumerate(messages):
        role = ("user", "assistant")[i % 2]
        content = msg["content"]
        if msg["role"] != role or not isinstance(content, str) or not content.strip():
            raise ValueError(f"Expected a nonempty {role} message at turn {i + 1}")
        if "<|im_start|>" in content or "<|im_end|>" in content:
            raise ValueError("ChatML delimiters in message text")
        tokens.extend(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids)
        start = len(tokens)
        tokens.extend(tokenizer.encode(content, add_special_tokens=False).ids)
        tokens.append(end)
        if role == "assistant":
            # Logit at i predicts token i+1. Include the turn terminator.
            targets.extend(range(start - 1, len(tokens) - 1))
        tokens.extend(tokenizer.encode("\n", add_special_tokens=False).ids)

    ids = np.asarray(tokens, dtype=np.int32)
    positions = np.asarray(targets, dtype=np.int32)
    windows = []
    # Keep a little previous context at a split without double-counting labels.
    left, covered = 0, 0
    while covered < len(ids):
        right = min(left + length, len(ids))
        lo, hi = np.searchsorted(positions, [max(0, covered - 1), right - 1])
        if hi > lo:
            windows.append((ids[left:right], positions[lo:hi] - left))
        covered = right
        left = right - min(256, length // 4)
    return windows


def read_data(path, tokenizer, args):
    rows = []
    with path.open() as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(encode(json.loads(line)["messages"], tokenizer, args.max_length))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if args.limit and len(rows) == args.limit:
                break
    if len(rows) <= args.val_size:
        raise ValueError("Need more conversations than --val-size")
    random.Random(args.seed).shuffle(rows)
    # Split before flattening so windows from one conversation stay together.
    if hasattr(args, "check_size"):
        args.check_windows = sum(len(row) for row in rows[: min(args.check_size, args.val_size)])
    valid = [w for row in rows[: args.val_size] for w in row]
    train = [w for row in rows[args.val_size :] for w in row]
    packs, used = [], 0
    for window in train:
        size = len(window[0])
        if not packs or used + size > args.max_length or not args.pack:
            packs.append([])
            used = 0
        packs[-1].append(window)
        used += size
    print(
        f"{len(rows)} conversations, {len(packs)} training sequences, "
        f"{sum(len(p) for _, p in train):,} training targets, {len(valid)} validation windows"
    )
    return packs, valid


def groups_for_pack(pack, budget=4096):
    """Batch similarly sized windows, bounding extra right padding to 12.5%."""
    group = []
    limit = length = 0
    for window in sorted(pack, key=lambda w: len(w[0])):
        # Short Metal vector attention has no backward pass.
        size = max(64, len(window[0]) - 1)
        if group and (size > limit or (len(group) + 1) * size > budget):
            yield length, group
            group = []
        if not group:
            limit = size + size // 8
        length = size
        group.append(window)
    if group:
        yield length, group
