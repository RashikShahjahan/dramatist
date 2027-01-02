"""Chunked differentiation of MLX-LM's gated delta kernel using MLX operations."""

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel

_CHUNK = 128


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


def _transpose(x):
    return x.swapaxes(-1, -2)


@mx.custom_function
def _scan(q, k, v, g, beta):
    # The MLX-LM kernel returns both the readout and the final FP32 state.
    # Save only the incoming state of each chunk for reverse mode.
    batch, length, heads, dim = q.shape
    state = mx.zeros((batch, heads, v.shape[-1], dim))
    inputs = (q, k, v, mx.exp(g), beta)
    states, outputs = [], []
    for i in range(0, length, _CHUNK):
        states.append(state)
        block = [x[:, i : i + _CHUNK] for x in inputs]
        y, state = gated_delta_kernel(*block, state)
        outputs.append(y)
    return mx.concatenate(outputs, axis=1), mx.stack(states, axis=2)


@_scan.vjp
def _backward(inputs, cotangents, outputs):
    """Differentiate the readout. The saved states are private to the scan."""
    _, states = outputs
    # Bound FP32 temporaries at 64K without cutting the recurrence or its
    # gradients. Heads are independent, so each group sees the entire window.
    _, length, heads, _ = inputs[0].shape
    if length > 8192 and heads > 2:
        pieces = []
        for i in range(0, heads, 2):
            part = [x[:, :, i : i + 2] for x in inputs]
            pieces.append(_head_grads(part, cotangents[0][:, :, i : i + 2], states[:, i : i + 2]))
        return tuple(mx.concatenate(gs, axis=2) for gs in zip(*pieces, strict=True))
    return _head_grads(inputs, cotangents[0], states)


def _head_grads(inputs, dy, states):
    batch, length, heads, dim = inputs[0].shape
    count = states.shape[2]
    pad = _CHUNK * count - length

    def chunks(x):
        x = x.astype(mx.float32).reshape(batch, length, heads, -1)
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad), (0, 0), (0, 0)])
        return x.swapaxes(1, 2).reshape(batch, heads, count, _CHUNK, -1)

    def restore(x, original):
        x = x.flatten(2, 3)[:, :, :length].swapaxes(1, 2)
        return x.reshape(original.shape).astype(original.dtype)

    q, k, v, g, beta = map(chunks, inputs)
    dy = chunks(dy)
    # The update is u_i = beta_i * residual_i. Within each chunk,
    # (I + lower @ diag(beta)) residual = v - (start * k) @ state_in.T.
    # Mask before exp to prevent overflow above the diagonal.
    prefix = mx.cumsum(g, axis=-2)
    decay = mx.tril(mx.exp(mx.tril(prefix - _transpose(prefix))))
    start = mx.exp(prefix)
    end = mx.exp(prefix[..., -1:, :] - prefix)
    read = (q @ _transpose(k)) * decay
    lower = mx.tril((k @ _transpose(k)) * decay, k=-1)
    inverse = _solve_lower(-lower * _transpose(beta))
    keys = start * k
    residual = inverse @ mx.addmm(v, keys, _transpose(states), alpha=-1)

    # Only the gradient of the boundary state depends on the next chunk.
    # Keep it transposed [K,V] to avoid copies in the sequential products.
    write = end * k
    carry = start[..., -1:, :]
    direct = _transpose(read) @ dy
    from_reads = _transpose(start * q) @ dy
    adjoint = mx.zeros((batch, heads, dim, v.shape[-1]))
    adjoints, direct_grads, value_grads = [], [], []
    for i in reversed(range(count)):
        adjoints.append(adjoint)
        p = mx.addmm(direct[:, :, i], write[:, :, i], adjoint)
        dv = _transpose(inverse[:, :, i]) @ (beta[:, :, i] * p)
        direct_grads.append(p)
        value_grads.append(dv)
        if i:
            adjoint = mx.addmm(
                carry[:, :, i] * adjoint + from_reads[:, :, i],
                _transpose(keys[:, :, i]),
                dv,
                alpha=-1,
            )
    adjoints = mx.stack(adjoints[::-1], axis=2)
    p = mx.stack(direct_grads[::-1], axis=2)
    dv = mx.stack(value_grads[::-1], axis=2)
    du = mx.addmm(p, _transpose(lower), dv, alpha=-1)
    dbeta = (du * residual).sum(-1, keepdims=True)
    u = residual * beta
    d_read = (dy @ _transpose(u)) * decay
    d_erase = mx.tril((dv @ _transpose(u)) * decay, k=-1)
    dq = mx.addmm(start * (dy @ states), d_read, k)
    dk = mx.addmm(end * (u @ _transpose(adjoints)) - start * (dv @ states), _transpose(d_read), q)
    dk = mx.addmm(dk, d_erase + _transpose(d_erase), k, alpha=-1)

    # The change in the state/adjoint inner product is dy.y - dv.v.
    # Reset at each boundary to avoid accumulating roundoff over long inputs.
    # Use q.dq = dy.y so this reduction sees the FP32 readout before rounding.
    change = (q * dq).sum(-1, keepdims=True) - (v * dv).sum(-1, keepdims=True)
    dg = mx.cumsum(change, axis=-2, reverse=True)
    if count > 1:
        boundary = (_transpose(states[:, :, 1:]) * adjoints[:, :, :-1]).sum((-1, -2), keepdims=True)
        dg = dg + mx.concatenate([boundary, mx.zeros_like(boundary[:, :, :1])], axis=2)
    dg[:, :, 0, 0] = 0  # Initial state is zero.
    return tuple(map(restore, (dq, dk, dv, dg, dbeta), inputs))


def chunk_delta(q, k, v, log_decay, beta):
    """Use only library kernels, keeping the state and gradient math in FP32."""
    if mx.default_device() == mx.gpu and mx.metal.is_available() and k.shape[-1] % 32 == 0:
        return _scan(q, k, v, log_decay, beta)[0].astype(q.dtype)
    return mx.fast.gated_delta_update(q, k, v, mx.exp(log_decay), beta)[0]
