"""Post-block residuals in Olmicro's own coordinates, before the final norm."""

import mlx.core as mx
import numpy as np
from mlx_lm.generate import BatchGenerator

from dramatist.models.olmicro.inference import sampler
from dramatist.models.olmicro.model import load

from .run import MAX_TOKENS, TEMPERATURE


def open_model(path):
    model = load(path)
    model.eval()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def prompt_ids(tokenizer, question, system=""):
    """Use the training ChatML boundaries even for the base without a template."""
    ids = []
    for role, content in (("system", system), ("user", question), ("assistant", "")):
        if role == "system" and not content:
            continue
        ids.extend(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False).ids)
        if role != "assistant":
            ids.extend(tokenizer.encode(content, add_special_tokens=False).ids)
            ids.append(tokenizer.token_to_id("<|im_end|>"))
            ids.extend(tokenizer.encode("\n", add_special_tokens=False).ids)
    return ids


def forward(model, tokens, cache=None, additions=None, response_start=None):
    """Return final pre-norm state and, on extraction only, per-layer response means."""
    backbone = model.model
    h = backbone.embed_norm(backbone.embed_tokens(tokens) * backbone.embed_scale)
    means = []
    for i, layer in enumerate(model.layers):
        h = layer(h, cache[i] if cache is not None else None)
        if additions and i in additions:
            h = h + additions[i].astype(h.dtype)
        if response_start is not None:
            means.append(h[0, response_start:].astype(mx.float32).mean(axis=0))
    return h, means


def measure(model, prefix, response):
    if not response or len(prefix) + len(response) > model.args.max_position_embeddings:
        raise ValueError("Expected a nonempty response within the model context")
    # Index the observed response tokens, not the preceding next-token predictors.
    _, means = forward(model, mx.array([prefix + response]), response_start=len(prefix))
    return np.asarray(mx.stack(means))


class Steered:
    """An inference-only view. Apply the same addition on prefill and cached steps."""

    def __init__(self, model, additions):
        self.model = model
        self.make_cache = model.make_cache
        self.additions = {i: mx.array(v) for i, v in additions.items()}

    def __call__(self, tokens, cache):
        h, _ = forward(self.model, tokens, cache, self.additions)
        return self.model.lm_head(self.model.model.norm(h[:, -1:]))


def generate(model, tokenizer, questions, seed, *, additions=None, system=""):
    """One independent sampling stream per question, shared across conditions."""
    stops = [tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")]
    prompts = [prompt_ids(tokenizer, q, system) for q in questions]
    if max(map(len, prompts)) + MAX_TOKENS > model.args.max_position_embeddings:
        raise ValueError("Prompt too long for 100 new tokens")
    generator = BatchGenerator(
        Steered(model, additions) if additions else model,
        prefill_batch_size=1,
        completion_batch_size=16,
        max_tokens=MAX_TOKENS,
        stop_tokens=[[t] for t in stops],
    )
    try:
        uids = generator.insert(
            prompts, samplers=[sampler(seed + i, TEMPERATURE, 0) for i in range(len(prompts))]
        )
        outputs = {uid: [] for uid in uids}
        finished = 0
        while finished < len(prompts):
            _, responses = generator.next()
            for r in responses:
                if r.finish_reason != "stop":
                    outputs[r.uid].append(r.token)
                if r.finish_reason:
                    finished += 1
    finally:
        generator.close()
    return [
        {"question": q, "ids": outputs[uid], "response": tokenizer.decode(outputs[uid])}
        for q, uid in zip(questions, uids, strict=True)
    ]
