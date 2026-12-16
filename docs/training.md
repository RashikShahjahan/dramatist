# Full-parameter supervised fine-tuning

```sh
hf auth login
dramatist train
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

The default output is `runs/sft`. Each completed epoch writes a standalone
checkpoint such as `runs/sft/epoch-1`. A mid-epoch stop writes `step-N`.
Earlier commands that used `--preset A` through `--preset D` should omit
the preset and set `--output` for each experiment.

## Training settings

All 275,493,760 Olmicro parameters train together, including the attention
and DeltaNet gates, convolutions, norms, embeddings and output head.
Use `--learning-rate` to change the peak rate for the entire model.

The [defaults](../configs/training/default.json) use a peak rate of 5e-5,
three epochs, 4,096-token sequences, 16 sequences per update and seed 42.
The learning rate warms up for 5% of updates and then follows cosine decay.
The trainer accumulates one sequence at a time and retains the final partial
batch. It normalizes gradients by the number of supervised tokens in the update.
The model uses BF16 with FP32 master weights, gradient accumulation and AdamW
moments. Weight decay is zero.

* ChatML has no system prompt. Every assistant message and its end token
  contributes to loss. User text, headers and padding are excluded.
* Packed conversations have independent attention and recurrent state. Windows
  of similar length run as separate rows in one batch.
  Use `--no-pack` to count each window separately. Long conversations
  use up to 256 tokens of overlap for context. Each target is counted once.
* `dramatist/models/olmicro/model.py` uses MLX-LM's loader and OLMo Hybrid components with Olmicro's
  normalization and gates. MLX-LM supplies SwiGLU, the gated RMSNorm,
  depthwise convolutions and the Metal DeltaNet kernel. Training uses
  that same kernel in 128-token chunks with the original eight heads.
  `delta.py` supplies its reverse-mode derivative in Python using built-in
  MLX matrix products and reductions. It saves FP32 states at chunk
  boundaries and reconstructs the intermediate updates during backpropagation.
  All Metal kernels come from MLX and MLX-LM.
