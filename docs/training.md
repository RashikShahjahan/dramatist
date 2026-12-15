# Train

```sh
hf auth login
dramatist train --preset A
```

The Zero dataset is gated. Request access on its dataset page before using
the default command. With an authorized local copy, skip login and pass
`--data /path/to/train.jsonl`. Each line contains a complete conversation.

```json
{"messages":[{"role":"user","content":"How was your walk?"},{"role":"assistant","content":"I followed a crow all the way home."}]}
```

To try one update with a small sample and check held-out loss, use

```sh
dramatist train --limit 8 --val-size 1 --batch-size 2 --max-steps 1 --output runs/check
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
* Packed conversations have independent attention and recurrent state. Windows
  of similar length run as separate rows in one batch. This changes which
  random dropout masks each window gets compared with older runs at the same
  seed. Use `--no-pack` to count each window separately. Long conversations
  use up to 256 tokens of overlap for context. Each target is counted once.
* `dramatist/models/olmicro/model.py` uses MLX-LM's loader and OLMo Hybrid components with Olmicro's
  normalization and gates. MLX-LM supplies SwiGLU, the gated RMSNorm,
  depthwise convolutions and the Metal DeltaNet kernel. Training uses
  that same kernel in 128-token chunks with the original eight heads.
  `delta.py` supplies its reverse-mode derivative in Python using built-in
  MLX matrix products and reductions. It saves FP32 states at chunk
  boundaries and reconstructs the intermediate updates during backpropagation.
  All Metal kernels come from MLX and MLX-LM.
