"""Olmicro for MLX-LM, following AllenAI's modeling_olmicro.py.

The OLMo Hybrid projections and weight layout are shared. Olmicro adds
peri-norm, gated NoPE attention, per-head QK norms and an embedding norm.
"""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.nn.utils import checkpoint
from mlx_lm.models import olmo_hybrid as hybrid
from mlx_lm.models.activations import swiglu
from mlx_lm.models.gated_delta import gated_delta_kernel, normalize_qk
from mlx_lm.utils import load_model

from .delta import chunk_delta


@dataclass
class ModelArgs(hybrid.ModelArgs):
    embed_scale: float = 1.0
    embedding_norm_eps: float = 1e-6
    use_attention_gate: bool = True
    use_head_qk_norm: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not (
            self.model_type == "olmicro"
            and self.use_attention_gate
            and self.use_head_qk_norm
            and not self.tie_word_embeddings
            and self.rope_theta is None
            and self.linear_num_value_heads == self.linear_num_key_heads
            and self.num_key_value_heads > 0
            and self.num_attention_heads % self.num_key_value_heads == 0
            and set(self.layer_types) <= {"linear_attention", "full_attention"}
        ):
            raise ValueError("Expected the untied NoPE Olmicro architecture")


class MLP(hybrid.MLP):
    def __call__(self, x):
        activation = mx.checkpoint(swiglu) if self.training else swiglu
        return self.down_proj(activation(self.gate_proj(x), self.up_proj(x)))


class DeltaNet(hybrid.GatedDeltaNet):
    def __call__(self, x, cache=None):
        b, t, _ = x.shape

        def project(linear, conv, dim, slot):
            history = cache[slot] if cache is not None else None
            y = self._apply_conv1d(linear(x), conv, history, cache, slot)
            return y.reshape(b, t, self.num_k_heads, dim)

        if cache is not None and cache.lengths is not None:
            raise ValueError("Prefill unpadded sequences before batching Olmicro decode")
        q = project(self.q_proj, self.q_conv1d, self.head_k_dim, 0)
        k = project(self.k_proj, self.k_conv1d, self.head_k_dim, 1)
        v = project(self.v_proj, self.v_conv1d, self.head_v_dim, 2)
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        beta = mx.sigmoid(self.b_proj(x)) * (2 if self.allow_neg_eigval else 1)
        g = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            self.a_proj(x).astype(mx.float32) + self.dt_bias
        )
        state = cache[3] if cache is not None else None
        if (
            not self.training
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
            and self.head_k_dim % 32 == 0
        ):
            if state is None:
                state = mx.zeros((b, self.num_k_heads, self.head_v_dim, self.head_k_dim))
            out, state = gated_delta_kernel(q, k, v, mx.exp(g), beta, state)
        elif cache is not None:
            out, state = mx.fast.gated_delta_update(q, k, v, mx.exp(g), beta, state)
        else:
            out = chunk_delta(q, k, v, g, beta)
        if cache is not None:
            cache[3] = state
        gate = self.g_proj(x).reshape(out.shape)
        # Recompute cheap pointwise activations instead of the whole block.
        norm = checkpoint(self.o_norm) if self.training else self.o_norm
        return self.o_proj(norm(out, gate).reshape(b, t, -1))


class Attention(hybrid.Attention):
    def __init__(self, args):
        super().__init__(args)
        self.q_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.attn_gate = nn.Linear(
            args.hidden_size, args.num_attention_heads * args.head_dim, bias=False
        )

    def __call__(self, x, cache=None):
        b, t, _ = x.shape
        shape = (b, t, self.num_attention_heads, self.head_dim)
        q = self.q_norm(self.q_proj(x).reshape(shape))
        kv_shape = (b, t, self.num_key_value_heads, self.head_dim)
        k = self.k_norm(self.k_proj(x).reshape(kv_shape)).swapaxes(1, 2)
        v = self.v_proj(x).reshape(kv_shape).swapaxes(1, 2)
        mask = hybrid.create_attention_mask(x, cache)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = (
            mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2),
                k,
                v,
                scale=self.scale,
                mask=mask,
            )
            .swapaxes(1, 2)
            .reshape(b, t, -1)
        )
        gate = mx.sigmoid(self.attn_gate(x).astype(mx.float32)).astype(y.dtype)
        return self.o_proj(y * gate)


class Block(nn.Module):
    def __init__(self, args, kind):
        super().__init__()
        if kind == "linear_attention":
            self.linear_attn = DeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ffn_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, cache=None):
        attn = self.linear_attn if "linear_attn" in self else self.self_attn
        h = x + self.post_attention_layernorm(attn(self.input_layernorm(x), cache))
        return h + self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(h)))


@mx.compile
def _dropout_scale(key, shape, keep, scale):
    # Key and shape are independent of the activation. Fusing the Bernoulli
    # draw with scaling saves a full elementwise pass in both directions.
    mask = mx.random.bernoulli(keep, shape, key=key)
    return mx.where(mask, scale, mx.zeros_like(scale))


class ReplayDropout(nn.Module):
    """A LoRA dropout mask defined by a key local to one block invocation."""

    def __init__(self, p):
        super().__init__()
        self.keep = 1 - p

    def __call__(self, x):
        if not self.training:
            return x
        return x * _dropout_scale(self._key, x.shape, self.keep, mx.array(1 / self.keep, x.dtype))


def checkpoint_block(layer, x, *, recompute=True):
    # Recomputing ordinary random dropout would change the backward pass.
    dropouts = [m for m in layer.modules() if isinstance(m, ReplayDropout)]
    if not dropouts:
        return checkpoint(layer)(x) if recompute else layer(x)
    keys = mx.random.randint(0, 2**31 - 1, (len(dropouts), 2), dtype=mx.uint32)

    def forward(h):
        for module, key in zip(dropouts, keys):
            module._key = key
        return layer(h)

    return checkpoint(layer, forward)(x) if recompute else forward(x)


class Backbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_scale = args.embed_scale
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.embedding_norm_eps)
        self.layers = [Block(args, kind) for kind in args.layer_types]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, tokens, *, keep_layers=0, cache=None):
        if cache is not None and self.training:
            raise ValueError("Call model.eval() before using a prompt cache")
        h = self.embed_norm(self.embed_tokens(tokens) * self.embed_scale)
        for i, layer in enumerate(self.layers):
            if self.training:
                h = checkpoint_block(layer, h, recompute=i < len(self.layers) - keep_layers)
            else:
                h = layer(h, cache[i] if cache is not None else None)
        return self.norm(h)


class Model(nn.Module):
    sanitize = hybrid.Model.sanitize
    make_cache = hybrid.Model.make_cache

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model = Backbone(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, tokens, cache=None):
        h = self.model(tokens, cache=cache)
        # Generation needs one distribution even for a long prompt.
        return self.lm_head(h if cache is None else h[:, -1:])


def load(path: Path):
    model, _ = load_model(path, get_model_classes=lambda config: (Model, ModelArgs))
    return model
