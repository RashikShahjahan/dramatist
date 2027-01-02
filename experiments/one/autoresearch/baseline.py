"""Copy of the production window schedule. Edit only the campaign's candidate.py."""

from mlx.nn.utils import checkpoint

MEMORY_MIB = 5120
CACHE_MIB = 512


def block(layer, x):
    """Compute one complete Olmicro block, preserving its parameters and gradients."""
    if "linear_attn" in layer:
        return checkpoint(layer)(x, window=True)
    return layer(x, window=True)
