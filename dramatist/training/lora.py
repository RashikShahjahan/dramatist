import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

from dramatist.common.profiles import ROOT, read_json
from dramatist.models.olmicro import model as olmicro

PRESETS = {}
for path in sorted((ROOT / "configs/training").glob("*.json")):
    settings = read_json(path)
    PRESETS[path.stem] = settings["rank"], settings["alpha"], settings["learning_rate"]

TARGETS = [
    f"{kind}.{proj}_proj" for kind in ("self_attn", "linear_attn") for proj in ("q", "k", "v", "o")
] + ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def adapt(model, preset):
    rank, alpha, _ = PRESETS[preset]
    model.freeze()
    linear_to_lora_layers(
        model,
        len(model.layers),
        {
            "rank": rank,
            "scale": alpha / rank,
            "dropout": 0.05,
            "keys": TARGETS,
        },
    )
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.dropout = olmicro.ReplayDropout(0.05)
    model.model.embed_tokens.unfreeze()
    model.lm_head.unfreeze()
    model.set_dtype(mx.bfloat16)
    model.train()
    params = dict(tree_flatten(model.trainable_parameters()))
    if len(params) != 14 * len(model.layers) + 2:
        raise RuntimeError("Unexpected trainable parameters. Check MLX-LM compatibility.")
    print(
        f"Run {preset}, rank {rank}, alpha {alpha}, {sum(p.size for p in params.values()):,} trainable parameters"
    )
