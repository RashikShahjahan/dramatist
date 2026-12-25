"""Shared MLX scan used in the previous Modal runs (8 or 16 heads)."""

import mlx.core as mx

from dramatist.models.olmicro import delta, model

SOURCE = r"""
 int lane = threadIdx.x;
 int row = blockIdx.y*blockDim.y+threadIdx.y;
 int bh = row/256, dv=row%256;
 int h=bh%HEADS, b=bh/HEADS;
 int T=length[0];
 float state[4];
 #pragma unroll
 for (int j=0;j<4;j++) state[j]=init[row*128+lane*4+j];
 for(int t=0;t<T;t++){
    int off=(b*T+t)*HEADS+h;
    float mem=0;
    #pragma unroll
    for(int j=0;j<4;j++){
      state[j]*=float(decay[off]);
      mem+=state[j]*float(k[off*128+lane*4+j]);
    }
    #pragma unroll
    for(int i=16;i;i>>=1) mem+=__shfl_xor_sync(0xffffffff,mem,i);
    float diff=(float(v[off*256+dv])-mem)*float(beta[off]);
    float value=0;
    #pragma unroll
    for(int j=0;j<4;j++){
      state[j]+=float(k[off*128+lane*4+j])*diff;
      value+=state[j]*float(q[off*128+lane*4+j]);
    }
    #pragma unroll
    for(int i=16;i;i>>=1) value+=__shfl_xor_sync(0xffffffff,value,i);
    if(lane==0) y[off*256+dv]=value;
 }
 #pragma unroll
 for(int j=0;j<4;j++) final_state[row*128+lane*4+j]=state[j];
"""


def checked_scan(heads):
    """Check the existing CUDA scan against native MLX before enabling it in this process."""
    if heads not in (8, 16) or mx.default_device() != mx.gpu:
        raise ValueError("Expected an 8- or 16-head Olmicro model on a Modal GPU")
    kernel = mx.fast.cuda_kernel(
        name=f"olmicro_delta{heads}",
        input_names=["q", "k", "v", "decay", "beta", "init", "length"],
        output_names=["y", "final_state"],
        source=SOURCE.replace("HEADS", str(heads)),
    )

    def forward(q, k, v, g, beta, state=None):
        batch, length, h, dim = q.shape
        if h != heads or dim != 128 or v.shape != (batch, length, h, 256):
            raise ValueError("Unexpected Olmicro shape")
        if state is None:
            state = mx.zeros((batch, h, 256, 128), mx.float32)
        if state.shape != (batch, h, 256, 128) or state.dtype != mx.float32:
            raise ValueError("Unexpected Olmicro state")
        return tuple(
            kernel(
                inputs=[q, k, v, g, beta, state, mx.array(length, mx.int32)],
                grid=(32, batch * h * 256, 1),
                threadgroup=(32, 4, 1),
                output_shapes=[v.shape, state.shape],
                output_dtypes=[q.dtype, mx.float32],
            )
        )

    mx.random.seed(9)
    q, k, v = [
        (mx.random.normal((2, 13, heads, d)) * 0.075).astype(mx.bfloat16) for d in (128, 128, 256)
    ]
    g = mx.random.uniform(0.8, 1.0, (2, 13, heads))
    b = mx.random.uniform(0.0, 2.0, (2, 13, heads)).astype(mx.bfloat16)
    state = mx.random.normal((2, heads, 256, 128)) * 0.1
    a, c = forward(q, k, v, g, b, state)
    x, y = mx.fast.gated_delta_update(q, k, v, g, b, state)
    if not mx.allclose(a, x, atol=0.002).item() or not mx.allclose(c, y, atol=0.001).item():
        raise RuntimeError("Modal scan failed its numeric check")
    return forward


def install(heads=None):
    """Use one kernel for a fixed run or dispatch by head count in mixed-size chat."""
    if heads is None:
        scans = {n: checked_scan(n) for n in (8, 16)}

        def forward(q, k, v, g, beta, state=None):
            return scans[q.shape[2]](q, k, v, g, beta, state)
    else:
        forward = checked_scan(heads)
    delta.gated_delta_kernel = forward
    model.chunk_delta = lambda q, k, v, g, b: delta._scan(q, k, v, g, b)[0].astype(q.dtype)
    mx.fast.gated_delta_update = forward
