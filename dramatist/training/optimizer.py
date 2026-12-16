import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map


def lr_factor(step, total):
    """One-based step. Reach peak after warmup, decay toward zero."""
    warmup = math.ceil(0.05 * total)
    if step <= warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup + 1)))


def make_update(master):
    """Fuse normalization, AdamW and casting while keeping the moments in FP32."""
    optimizer = optim.AdamW(0.0, weight_decay=0.0, bias_correction=True)
    optimizer.init(master)
    state = optimizer.state

    def update(weights, grads, tokens, learning_rate):
        optimizer.learning_rate = learning_rate
        grads = tree_map(lambda g: g / tokens, grads)
        weights = optimizer.apply_gradients(grads, weights)
        return weights, tree_map(lambda p: p.astype(mx.bfloat16), weights)

    return mx.compile(update, inputs=state, outputs=state), state
