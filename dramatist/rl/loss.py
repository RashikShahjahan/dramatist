"""GRPO with a frozen reference, asymmetric clipping and DAPO token reduction."""

import math

import mlx.core as mx
from mlx import nn


def advantages(rewards):
    if min(rewards) == max(rewards):
        return [0.0] * len(rewards)
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / max(std, 1e-8) for r in rewards]


def log_probs(model, prompt, completion):
    # Logit at the last prompt token predicts the first action. Keep short sequences
    # out of the Metal vector attention path, which has no backward pass.
    ids = prompt + completion[:-1]
    x = mx.array([ids + [0] * max(0, 64 - len(ids))])
    h = model.model(x)[0, len(prompt) - 1 : len(ids)]
    logits = model.lm_head(h)
    targets = mx.array(completion)
    if mx.default_device() == mx.gpu:
        return -mx.fast.cross_entropy(logits, targets)
    return -nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")


def objective(current, old, reference, advantage, beta, low, high):
    ratio = mx.exp(current - old)
    clipped = mx.clip(ratio, 1 - low, 1 + high)
    surrogate = mx.minimum(ratio * advantage, clipped * advantage)
    delta = reference - current
    kl = mx.exp(delta) - 1 - delta
    # Divide once by all sampled tokens across the update in the trainer.
    return (beta * kl - surrogate).sum()


def loss(model, prompt, row, reference, settings):
    current = log_probs(model, prompt, row["tokens"])
    return objective(
        current,
        mx.array(row["old"]),
        reference,
        row["advantage"],
        settings.beta,
        settings.clip_low,
        settings.clip_high,
    )
