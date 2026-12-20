"""Moving Castles SFT adapters for the Olmicro family."""

import torch
from torch import nn

RANK = 64
ALPHA = 128
DROPOUT = 0.05
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        opts = {"device": base.weight.device, "dtype": base.weight.dtype, "bias": False}
        self.a = nn.Linear(base.in_features, RANK, **opts)
        self.b = nn.Linear(RANK, base.out_features, **opts)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        return self.base(x) + self.b(self.a(self.dropout(x))) * (ALPHA / RANK)


def attach(model):
    model.requires_grad_(False)
    model.model.embed_tokens.requires_grad_(True)
    model.lm_head.requires_grad_(True)
    for layer in model.model.layers:
        attention = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
        for name in TARGETS:
            parent = attention if name in TARGETS[:4] else layer.mlp
            setattr(parent, name, LoRALinear(getattr(parent, name)))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


@torch.no_grad()
def merged_state(model):
    """Export dense CPU tensors without changing the next epoch's training state."""
    state = model.state_dict()
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            base = state.pop(f"{name}.base.weight")
            a = state.pop(f"{name}.a.weight")
            b = state.pop(f"{name}.b.weight")
            dense = torch.addmm(base.float(), b.float(), a.float(), alpha=ALPHA / RANK)
            state[f"{name}.weight"] = dense.to(dtype=base.dtype, device="cpu")
            if module.base.bias is not None:
                state[f"{name}.bias"] = state.pop(f"{name}.base.bias")
    return {name: tensor.cpu() for name, tensor in state.items()}
