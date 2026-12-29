"""Sample independent continuations for one or all Olmicro checkpoints."""

import secrets
from itertools import zip_longest

from tokenizers import Tokenizer

MODELS = ("base", "sft", "rl")
STOPS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


def recipients(turn, keys):
    # Older saved comparisons always went to all three models.
    target = turn.get("target", "all")
    if target == "all":
        return keys
    if target not in keys:
        raise ValueError("Choose one of the selected models or all models")
    return (target,)


def validate(request, keys=MODELS):
    if not isinstance(request, dict) or not isinstance(request.get("turns"), list):
        raise TypeError("Expected a conversation")
    for key, low, high in (
        ("temperature", 0, 2),
        ("presence_penalty", -2, 2),
        ("max_tokens", 1, 1024),
    ):
        value = request.get(key)
        types = (int,) if key == "max_tokens" else (int, float)
        if type(value) not in types or not low <= value <= high:
            raise ValueError(f"Expected {key} between {low} and {high}")

    def check(text, user=False):
        if not isinstance(text, str) or (user and not text.strip()):
            raise ValueError("Expected a message")
        if any(stop in text for stop in STOPS):
            raise ValueError("Remove special model tokens from the message")
        text.encode("utf-8")

    check(request.get("prompt"), user=True)
    seed = request.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Expected a 32-bit unsigned seed")
    selected = recipients(request, keys)
    for turn in request["turns"]:
        if not isinstance(turn, dict) or not isinstance(turn.get("replies"), dict):
            raise TypeError("Incomplete conversation")
        check(turn.get("prompt"), user=True)
        if set(turn["replies"]) != set(recipients(turn, keys)):
            raise ValueError("Replies must match the selected models")
        for reply in turn["replies"].values():
            check(reply)
    return selected


def selection(request, catalog, *, limit=3):
    keys = request.get("models") if isinstance(request, dict) else None
    if (
        not isinstance(keys, list)
        or not 1 <= len(keys) <= limit
        or any(not isinstance(k, str) or k not in catalog for k in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"Select 1 to {limit} different models from the catalog.")
    return validate(request, keys)


def messages(request, name):
    for turn in request["turns"]:
        if name in turn["replies"]:
            yield {"role": "user", "content": turn["prompt"]}
            yield {"role": "assistant", "content": turn["replies"][name]}
    yield {"role": "user", "content": request["prompt"]}


def chatml(request, name):
    # The original base has no chat template. Give it the same boundaries as SFT.
    return (
        "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages(request, name)
        )
        + "<|im_start|>assistant\n"
    )


class Checkpoint:
    def __init__(self, path):
        import mlx.core as mx

        from dramatist.models.olmicro.model import load

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.stops = {self.tokenizer.token_to_id(token) for token in STOPS}
        if None in self.stops:
            raise ValueError(f"Missing Olmicro special tokens in {path}")
        self.model = load(path)
        self.model.eval()
        self.model.set_dtype(mx.bfloat16)
        mx.eval(self.model.parameters())

    def reply(self, text, seed, request):
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        from dramatist.models.olmicro.inference import sampler

        prompt = self.tokenizer.encode(text, add_special_tokens=False).ids
        limit = request["max_tokens"]
        if len(prompt) + limit > self.model.args.max_position_embeddings:
            raise ValueError("Context window full. Shorten your message or start a new chat.")
        tokens = generate_step(
            mx.array(prompt),
            self.model,
            max_tokens=limit,
            sampler=sampler(seed, request["temperature"], request["presence_penalty"]),
        )
        yield from snapshots((token for token, _ in tokens), self.tokenizer, self.stops, limit)


def snapshots(tokens, tokenizer, stops, limit):
    ids = []
    for token in tokens:
        finish = None
        if token in stops:
            finish = "stop"
        else:
            ids.append(token)
            if len(ids) == limit:
                finish = "length"
        # Snapshots can correct partial UTF-8 at the end of an earlier update.
        if finish or len(ids) % 4 == 1:
            yield {"text": tokenizer.decode(ids), "tokens": len(ids), "finish": finish}
        else:
            yield None
        if finish:
            return


def compare(models, request):
    yield from local_updates(models, request, validate(request))


def local_updates(models, request, selected):
    seed = request.get("seed")
    if seed is None:
        seed = secrets.randbits(32)
    streams = [models[name].reply(chatml(request, name), seed, request) for name in selected]
    # Advance each active model once per round on one device thread.
    for updates in zip_longest(*streams):
        batch = {name: row for name, row in zip(selected, updates, strict=True) if row}
        if batch:
            yield batch
