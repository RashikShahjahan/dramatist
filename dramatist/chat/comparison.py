"""Sample independent continuations for one or all Olmicro checkpoints."""

import secrets
from itertools import zip_longest

from tokenizers import Tokenizer

MODELS = ("base", "sft", "rl")
STOPS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")


def recipients(turn):
    # Older saved comparisons always went to all three models.
    target = turn.get("target", "all")
    if target == "all":
        return MODELS
    if target not in MODELS:
        raise ValueError("Choose Base, SFT, RL or all models")
    return (target,)


def validate(request):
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
    selected = recipients(request)
    for turn in request["turns"]:
        if not isinstance(turn, dict) or not isinstance(turn.get("replies"), dict):
            raise TypeError("Incomplete conversation")
        check(turn.get("prompt"), user=True)
        if set(turn["replies"]) != set(recipients(turn)):
            raise ValueError("Replies must match the selected models")
        for reply in turn["replies"].values():
            check(reply)
    return selected


def chatml(request, name):
    # The original base has no chat template. Give it the same boundaries as SFT.
    parts = []
    for turn in request["turns"]:
        if name not in turn["replies"]:
            continue
        parts.append(f"<|im_start|>user\n{turn['prompt']}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{turn['replies'][name]}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{request['prompt']}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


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
        ids = []
        for token, _ in tokens:
            finish = None
            if token in self.stops:
                finish = "stop"
            else:
                ids.append(token)
                if len(ids) == limit:
                    finish = "length"
            # Send snapshots so partial UTF-8 at the end of one update can be corrected.
            if finish or len(ids) % 4 == 1:
                yield {"text": self.tokenizer.decode(ids), "tokens": len(ids), "finish": finish}
            else:
                yield None
            if finish:
                return


def compare(models, request):
    selected = validate(request)
    seed = secrets.randbits(32)
    streams = [models[name].reply(chatml(request, name), seed, request) for name in selected]
    # Advance each active model once per round on one MLX thread.
    for updates in zip_longest(*streams):
        batch = {name: row for name, row in zip(selected, updates, strict=True) if row}
        if batch:
            yield batch
