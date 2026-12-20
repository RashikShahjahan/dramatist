import math


def lr_factor(step, total):
    """One-based step. Reach peak after warmup, decay toward zero."""
    warmup = math.ceil(0.05 * total)
    if step <= warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup + 1)))
