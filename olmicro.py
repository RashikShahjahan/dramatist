"""Olmicro-275M for MLX-LM, following AllenAI's modeling_olmicro.py.

The OLMo Hybrid projections and weight layout are shared. Olmicro adds
peri-norm, gated NoPE attention, per-head QK norms and an embedding norm.
"""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.nn.utils import checkpoint
from mlx_lm.models import olmo_hybrid as hybrid
from mlx_lm.models.gated_delta import normalize_qk
from mlx_lm.utils import load_model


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
            and self.num_attention_heads == self.num_key_value_heads
            and set(self.layer_types) <= {"linear_attention", "full_attention"}
        ):
            raise ValueError("Expected the untied NoPE Olmicro architecture")


def _solve_lower(lower):
    """Invert I-L for a strictly lower triangular L, batching diagonal blocks."""
    n = lower.shape[-1]
    if n == 2:
        return mx.eye(n) + lower
    # Block substitution avoids large cancelling powers of L on repeated text.
    mid = n // 2
    diag = mx.concatenate([lower[..., :mid, :mid], lower[..., mid:, mid:]], axis=-3)
    a, d = mx.split(_solve_lower(diag), 2, axis=-3)
    c = d @ lower[..., mid:, :mid] @ a
    return mx.concatenate(
        [
            mx.concatenate([a, mx.zeros_like(a)], axis=-1),
            mx.concatenate([c, d], axis=-1),
        ],
        axis=-2,
    )


def chunk_delta(q, k, v, log_decay, beta):
    """Differentiable gated delta rule on normalized, scaled Q/K.

    Propagate one FP32 state per 64 tokens instead of retaining a state per
    token for backprop. Inputs are [batch, time, heads, dim] or [B,T,H].
    """
    batch, length, heads, dim = q.shape
    size = 64
    count = (length + size - 1) // size

    def chunks(x):
        x = x.astype(mx.float32).reshape(batch, length, heads, -1)
        x = mx.pad(x, [(0, 0), (0, count * size - length), (0, 0), (0, 0)])
        return x.swapaxes(1, 2).reshape(batch, heads, count, size, -1)

    dtype = q.dtype
    q, k, v, g, beta = map(chunks, (q, k, v, log_decay, beta))
    g = mx.cumsum(g, axis=-2)
    # Mask *before* exponentiation to avoid overflow above the diagonal.
    diff = g - g.swapaxes(-1, -2)
    decay = mx.tril(mx.exp(mx.tril(diff)))
    kt = k.swapaxes(-1, -2)
    lower = -mx.tril(((beta * k) @ kt) * decay, k=-1)
    inverse = _solve_lower(lower)

    prefix = mx.exp(g)
    values = inverse @ (beta * v)
    keys = inverse @ (beta * k * prefix)
    attention = (q @ kt) * decay
    query = q * prefix
    tail = g[..., -1:, :]
    write = (k * mx.exp(tail - g)).swapaxes(-1, -2)
    carry = mx.exp(tail)
    state = mx.zeros((batch, heads, dim, v.shape[-1]))
    outputs = []
    for i in range(count):
        update = values[:, :, i] - keys[:, :, i] @ state
        outputs.append(query[:, :, i] @ state + attention[:, :, i] @ update)
        state = carry[:, :, i] * state + write[:, :, i] @ update
    return mx.concatenate(outputs, axis=2)[:, :, :length].swapaxes(1, 2).astype(dtype)


class DeltaNet(hybrid.GatedDeltaNet):
    def __call__(self, x):
        b, t, _ = x.shape

        def project(linear, conv, dim):
            y = self._apply_conv1d(linear(x), conv, None, None, 0)
            return y.reshape(b, t, self.num_k_heads, dim)

        q = project(self.q_proj, self.q_conv1d, self.head_k_dim)
        k = project(self.k_proj, self.k_conv1d, self.head_k_dim)
        v = project(self.v_proj, self.v_conv1d, self.head_v_dim)
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        beta = mx.sigmoid(self.b_proj(x)) * (2 if self.allow_neg_eigval else 1)
        g = -mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(
            self.a_proj(x).astype(mx.float32) + self.dt_bias
        )
        out = chunk_delta(q, k, v, g, beta)
        gate = self.g_proj(x).reshape(out.shape)
        return self.o_proj(self.o_norm(out, gate).reshape(b, t, -1))


class Attention(hybrid.Attention):
    def __init__(self, args):
        super().__init__(args)
        self.q_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        self.attn_gate = nn.Linear(
            args.hidden_size, args.num_attention_heads * args.head_dim, bias=False
        )

    def __call__(self, x):
        b, t, _ = x.shape
        shape = (b, t, self.num_attention_heads, self.head_dim)
        q = self.q_norm(self.q_proj(x).reshape(shape))
        k = self.k_norm(self.k_proj(x).reshape(shape))
        v = self.v_proj(x).reshape(shape)
        y = (
            mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2),
                k.swapaxes(1, 2),
                v.swapaxes(1, 2),
                scale=self.scale,
                mask="causal",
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
        self.mlp = hybrid.MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ffn_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x):
        attn = self.linear_attn if "linear_attn" in self else self.self_attn
        h = x + self.post_attention_layernorm(attn(self.input_layernorm(x)))
        return h + self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(h)))


class ReplayDropout(nn.Module):
    """A LoRA dropout mask defined by a key local to one block invocation."""

    def __init__(self, p):
        super().__init__()
        self.keep = 1 - p

    def __call__(self, x):
        if not self.training:
            return x
        mask = mx.random.bernoulli(self.keep, x.shape, key=self._key)
        return (x * mask) * (1 / self.keep)


def checkpoint_block(layer, x):
    # Recomputing ordinary random dropout would change the backward pass.
    dropouts = [m for m in layer.modules() if isinstance(m, ReplayDropout)]
    keys = mx.random.randint(0, 2**31 - 1, (len(dropouts), 2), dtype=mx.uint32)

    def forward(h):
        for module, key in zip(dropouts, keys):
            module._key = key
        return layer(h)

    return checkpoint(layer, forward)(x)


class Backbone(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_scale = args.embed_scale
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.embedding_norm_eps)
        self.layers = [Block(args, kind) for kind in args.layer_types]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, tokens):
        h = self.embed_norm(self.embed_tokens(tokens) * self.embed_scale)
        for layer in self.layers:
            h = checkpoint_block(layer, h) if self.training else layer(h)
        return self.norm(h)


class Model(nn.Module):
    sanitize = hybrid.Model.sanitize

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model = Backbone(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, tokens):
        return self.lm_head(self.model(tokens))


def load(path: Path):
    model, _ = load_model(path, get_model_classes=lambda config: (Model, ModelArgs))
    return model
