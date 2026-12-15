"""Batched on-policy sampling. Never reconstruct training tokens from decoded text."""

import mlx.core as mx


def sample(model, prompt, tokenizer, count, max_tokens, seed):
    """Draw at unit temperature. Save the actual behavior log probability including EOS."""
    model.eval()
    cache = model.make_cache()
    eos = tokenizer.token_to_id("<|im_end|>")
    inputs = mx.array([prompt] * count)
    key = mx.random.key(seed)
    rows = [{"tokens": [], "old": [], "finish": "length"} for _ in range(count)]
    for _ in range(max_tokens):
        logits = model(inputs, cache=cache)[:, -1].astype(mx.float32)
        key, draw = mx.random.split(key)
        inputs = mx.random.categorical(logits, key=draw)[:, None]
        selected = mx.take_along_axis(logits, inputs, axis=-1)[:, 0]
        logp = selected - mx.logsumexp(logits, axis=-1)
        mx.eval(inputs, logp)
        for row, token, prob in zip(rows, inputs[:, 0].tolist(), logp.tolist(), strict=True):
            if row["finish"] == "stop":
                continue
            row["tokens"].append(token)
            row["old"].append(prob)
            if token == eos:
                row["finish"] = "stop"
        if all(row["finish"] == "stop" for row in rows):
            break
    for row in rows:
        tokens = row["tokens"]
        if row["finish"] == "stop":
            tokens = tokens[:-1]
        row["text"] = tokenizer.decode(tokens, skip_special_tokens=False)
    return rows
