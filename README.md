# Zero SFT on Olmicro

Train [Olmicro-275M Base](https://huggingface.co/allenai/olmicro-275m-base)
on [Zero](https://huggingface.co/datasets/movingcastles/zero-prod-6k) with
MLX-LM on Apple Silicon. Run A applies the [Moving Castles SFT recipe](https://movingcastles.world/posts/zero#supervised-learning)
to the smaller backbone.

## Run

Use Python 3.12 on a Mac with Metal. The workspace already has a virtual
environment. For a fresh checkout, create one with the first two commands.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
hf auth login
python sft.py --preset A
```

The Zero dataset is gated. Request access on its dataset page before using
the default command. With an authorized local copy, skip login and pass
`--data /path/to/train.jsonl`. Each line contains a complete conversation.

```json
{"messages":[{"role":"user","content":"How was your walk?"},{"role":"assistant","content":"I followed a crow all the way home."}]}
```

To try one update with a small sample and check held-out loss, use

```sh
python sft.py --limit 8 --val-size 1 --batch-size 2 --max-steps 1 --output runs/check
```

Each run needs a fresh output directory. The default uses all training
conversations. Set the same `--val-size` across runs to evaluate on the same
held-out conversations after each epoch. The split happens before windowing.
`--model /path/to/olmicro` uses a local base checkpoint.

## Presets

| Preset | Rank | Alpha | LoRA peak LR | Embedding and head peak LR |
| --- | ---: | ---: | ---: | ---: |
| A | 64 | 128 | 5e-5 | 5e-5 |
| B | 8 | 16 | 5e-5 | 5e-5 |
| C | 8 | 16 | 1e-4 | 5e-5 |
| D | 16 | 32 | 1e-4 | 5e-5 |

All presets use three epochs, 4,096-token sequences, one sequence per
microbatch, 16 microbatches per update, 5% warmup then cosine decay,
and seed 42. The final partial batch is retained. Gradients are normalized
by the number of supervised tokens across the update. The model uses BF16
with FP32 master weights, gradient accumulation and AdamW moments. Weight
decay is zero. LoRA dropout is 0.05 and MLX-LM scale is alpha divided by rank.

* Every block gets LoRA on Q, K, V, output and MLP gate, up and down projections.
  Extra DeltaNet gates stay frozen. Both embedding and output matrices train in full.
* ChatML has no system prompt. Every assistant message and its end token
  contributes to loss. User text, headers and padding are excluded.
* Packed conversations have independent attention and recurrent state. Use
  `--no-pack` to count each window separately. Long conversations use up to
  256 tokens of overlap for context. Each target is counted once.
* `olmicro.py` uses MLX-LM's loader and OLMo Hybrid components with Olmicro's
  normalization and gates. The differentiable chunked recurrence and
  checkpointed blocks keep long sequences practical on Metal.

## Checkpoints and tests

Each epoch writes a merged Hugging Face checkpoint to
`runs/<preset>/epoch-N/` (about 530 MiB). A mid-epoch stop writes `step-N/`.
The folder includes the tokenizer, ChatML template, training settings and
the original AllenAI model files when present. Training never imports
downloaded Python. These exports contain model weights only, without
optimizer state. Load the merged weights for an MLX forward pass with
`olmicro.load(Path("runs/A/epoch-3"))`. Stock MLX-LM does not register Olmicro.

Run `python -m unittest -v` for offline tests of multi-turn masking, window
boundaries, scheduling, dropout replay and DeltaNet outputs and gradients.

## Verify the MLX port against AllenAI

From the repository root on a Mac with Metal, run

```sh
uv run --python 3.12 verify_olmicro.py --long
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
of each 64-token chunk boundary, including the final token. The SFT check
uses two synthetic conversations, one spanning a chunk boundary. It keeps
activation checkpointing enabled, disables dropout for deterministic comparison
and uses nonzero LoRA factors to exercise both gradients. The unit tests
cover dropout replay separately. These checks cover the uncached SFT path.
They do not establish BF16 gradient parity or predict training quality.
