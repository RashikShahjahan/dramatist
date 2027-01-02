import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.nn.utils import checkpoint

from .dataset import groups_for_pack


def pack_loss(model, pack):
    # Each row has independent causal attention, convolution and delta state.
    # Gather targets before projecting to the 100k-way vocabulary.
    hidden, labels = [], []
    groups = list(groups_for_pack(pack))
    padded = sum(len(group) * length for length, group in groups)
    # Retain the last blocks (first to be released during backprop). Budget
    # across the whole pack, including padding, not each group independently.
    keep = 0
    if model.training and model.lm_head.weight.dtype == mx.bfloat16:
        budget = 4096 if mx.device_info()["memory_size"] >= 16 * 2**30 else 128
        keep = min(len(model.layers), budget * len(model.layers) // padded)
    for length, group in groups:
        x = np.zeros((len(group), length), dtype=np.int32)
        indices = []
        for row, (ids, pos) in enumerate(group):
            x[row, : len(ids) - 1] = ids[:-1]
            indices.append(pos + row * length)
            labels.append(ids[pos + 1])
        h = model.model(mx.array(x), keep_layers=keep)
        hidden.append(h.reshape(-1, h.shape[-1])[mx.array(np.concatenate(indices))])
    return selected_loss(model, mx.concatenate(hidden), mx.array(np.concatenate(labels)))


def window_loss(model, pack, *, window_block=None):
    """One fixed-width window, including the final position and all masked history."""
    ((ids, positions),) = pack
    hidden = model.model(
        mx.array(ids)[None],
        window=len(ids) > 8192 or window_block is not None,
        window_block=window_block,
    )[0]
    return selected_loss(model, hidden[mx.array(positions)], mx.array(ids[positions + 1]))


def selected_loss(model, hidden, labels):
    def cross_entropy(states, targets):
        logits = model.lm_head(states)
        if mx.default_device() == mx.gpu:
            # Fused reduction returns FP32 even for BF16 logits.
            return mx.fast.cross_entropy(logits, targets).sum()
        return nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="sum")

    # Keep up to ~400 MiB of BF16 logits. Recompute larger projections in
    # bounded chunks to avoid materializing the entire vocabulary at once.
    if len(labels) <= 2048:
        return cross_entropy(hidden, labels)

    def chunk_loss(states, targets):
        # Checkpoint differentiates all positional inputs. Capture integer
        # targets so only the head weights and hidden states get gradients.
        if model.training:
            return checkpoint(model.lm_head, lambda x: cross_entropy(x, targets))(states)
        return cross_entropy(states, targets)

    return sum(
        chunk_loss(hidden[i : i + 512], labels[i : i + 512]) for i in range(0, len(labels), 512)
    )
