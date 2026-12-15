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
    adapter_opt, dense_opt = [
        optim.AdamW(0.0, weight_decay=0.0, bias_correction=True) for _ in range(2)
    ]
    optimizer = optim.MultiOptimizer(
        [adapter_opt, dense_opt], [lambda name, _: name.endswith(("lora_a", "lora_b"))]
    )
    optimizer.init(master)
    state = optimizer.state

    def update(weights, grads, tokens, adapter_lr, dense_lr):
        adapter_opt.learning_rate = adapter_lr
        dense_opt.learning_rate = dense_lr
        grads = tree_map(lambda g: g / tokens, grads)
        weights = optimizer.apply_gradients(grads, weights)
        return weights, tree_map(lambda p: p.astype(mx.bfloat16), weights)

    return mx.compile(update, inputs=state, outputs=state), state
