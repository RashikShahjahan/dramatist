import json
import shutil

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear
from tokenizers import Tokenizer

TEMPLATE = """{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"""


def export(model, source, dest, metadata):
    """Merge a copy into HF layout so later epochs can keep training LoRA."""
    dest.mkdir(parents=True, exist_ok=False)
    weights = dict(tree_flatten(model.parameters()))
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            for key in ("linear.weight", "lora_a", "lora_b"):
                del weights[f"{name}.{key}"]
            weights[f"{name}.weight"] = layer.fuse().weight
    for name, weight in weights.items():
        if name.endswith("conv1d.weight"):
            weights[name] = weight.swapaxes(1, 2)
    mx.save_safetensors(str(dest / "model.safetensors"), weights, metadata={"format": "pt"})
    for name in (
        "config.json",
        "tokenizer.json",
        "configuration_olmicro.py",
        "modeling_olmicro.py",
    ):
        if (source / name).exists():
            shutil.copyfile(source / name, dest / name)
    tok = json.loads((source / "tokenizer_config.json").read_text())
    tok["eos_token"] = "<|im_end|>"
    (dest / "tokenizer_config.json").write_text(json.dumps(tok, indent=2))
    (dest / "chat_template.jinja").write_text(TEMPLATE)
    (dest / "generation_config.json").write_text(
        json.dumps(
            {
                "eos_token_id": Tokenizer.from_file(str(source / "tokenizer.json")).token_to_id(
                    "<|im_end|>"
                )
            }
        )
    )
    (dest / "training.json").write_text(json.dumps(metadata, default=str, indent=2))
    print(f"Saved merged model to {dest}", flush=True)
