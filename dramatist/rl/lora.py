from mlx.utils import tree_unflatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

from dramatist.models.olmicro import model as olmicro

TARGETS = [
    f"{kind}.{proj}_proj" for kind in ("self_attn", "linear_attn") for proj in ("q", "k", "v", "o")
] + ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def attach_lora(model, rank, alpha, dropout):
    model.freeze()
    linear_to_lora_layers(
        model,
        len(model.layers),
        {
            "rank": rank,
            "scale": alpha / rank,
            "dropout": dropout,
            "keys": TARGETS,
        },
    )
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.dropout = olmicro.ReplayDropout(dropout)


def merge_lora(model):
    """Fuse the final GRPO policy in place after saving its resumable state."""
    merged = [
        (name, layer.fuse())
        for name, layer in model.named_modules()
        if isinstance(layer, LoRALinear)
    ]
    model.update_modules(tree_unflatten(merged))
