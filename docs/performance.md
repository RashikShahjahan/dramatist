# M4 performance

Run `dramatist benchmark` with the base checkpoint cached locally or pass
`--model /path/to/olmicro`. It times BF16 backbone inference and preset A
forward plus backward on synthetic windows with half the tokens supervised.
Rates count all window tokens, excluding padding. Each measurement synchronizes
MLX and reports the median after warmup. The training log also reports tokens
per second for whole updates, including accumulation and AdamW.

Use `dramatist benchmark --profile 4096` to time the MLP, DeltaNet,
full attention, a complete block with and without recomputation, and the
vocabulary projection with loss. Each includes backward through the inputs
and trainable parameters. The timings overlap because a block contains both
DeltaNet and an MLP.

On a 16 GB Mac, a single 4,096-token window retains the block activations
needed for backpropagation. The trainer recomputes SwiGLU and the gated
output norm, saving memory without repeating the large projections. Larger
padded packs and smaller machines also recompute some full blocks. More
than 2,048 supervised targets trigger checkpointed 512-row vocabulary
projections. Compare runs under similar system load and memory pressure.

## Checkpoints and tests

Each epoch writes a merged Hugging Face checkpoint to
`runs/<preset>/epoch-N/` (about 530 MiB). A mid-epoch stop writes `step-N/`.
The folder includes the tokenizer, ChatML template, training settings and
the original AllenAI model files when present. Training never imports
downloaded Python. These exports contain model weights only, without
optimizer state. Load the merged weights for an MLX forward pass with
`from dramatist.models.olmicro import model as olmicro` and
`olmicro.load(Path("runs/A/epoch-3"))`. Stock MLX-LM does not register Olmicro.

Run `python -m unittest -v` for offline tests of multi-turn masking, window
boundaries, scheduling, dropout replay, batched loss, chunked output projection,
compiled AdamW and DeltaNet outputs and gradients across chunk boundaries.
With repeated token IDs, the order of BF16 embedding gradient
accumulation on Metal can vary between runs even with a fixed seed.

## Verify the MLX port against AllenAI

From the repository root on a Mac with Metal, run

```sh
dramatist verify --long
```

Omit `--long` for a quicker check through 257 tokens. The first run needs the
public base checkpoint and a separate uv environment with PyTorch. No Zero
data is required. The verifier checks SHA-256 hashes before executing the
pinned [AllenAI reference code](https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06)
on CPU. The SFT script itself has no PyTorch dependency.

The checks fail with a nonzero exit status on a mismatch. These are local
regression thresholds for this checkpoint and these inputs.

| Check | Acceptance criterion |
| --- | --- |
| Converted parameters | Identical keys and values after reversing convolution transposes |
| FP32 embedding norm, every block and final norm | Relative L2 error below 1e-4 at each stage |
| FP32 logits over the entire vocabulary | Maximum absolute difference below 0.002 |
| BF16 MLX predictions versus FP32 PyTorch | Mean KL divergence below 0.02 nats |
| FP32 mean assistant-token loss | Absolute difference below 1e-4 |
| FP32 gradients of every trainable tensor in A | Relative L2 error below 0.001 per tensor |

The forward pass checks every position through 257 tokens. At 4,096 tokens
it checks all hidden states and samples logits at the start and both sides
of each 64-token interval boundary, including the final token. The SFT check
uses two synthetic conversations, one spanning a chunk boundary. It keeps
activation checkpointing enabled, disables dropout for deterministic comparison
and uses nonzero LoRA factors to exercise both gradients. The unit tests
cover dropout replay separately. These checks cover the uncached SFT path.
They do not establish BF16 gradient parity or predict training quality.
