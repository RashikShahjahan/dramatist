# Supervised fine-tuning

On Apple Silicon, install `uv pip install -e '.[train]'`. For a remote GPU,
skip to [Modal training](#modal-gpu-training).

To train on the gated [Zero dataset](https://huggingface.co/datasets/movingcastles/zero-prod-6k),
request access first. For local [filtered data](filtering.md), use
`dramatist train --data runs/pilot/filtered/train.jsonl` and skip Hugging Face login.

```sh
hf auth login
wandb login
dramatist train
```

## Training metrics

Local SFT, Modal SFT and RL log to the W&B project `dramatist`, with the output
directory name as the run name. Override these with `WANDB_PROJECT` and
`WANDB_NAME`. Use `WANDB_MODE=offline` to save history under `<output>/wandb/`
for later sync, or `WANDB_MODE=disabled` to skip tracking. Online resumes use
the run ID in `<output>/wandb-id`. Keep the same project and entity on resume.
Offline restarts produce separate local histories. Planning starts no run.

For Modal, create a Modal secret named `wandb` containing `WANDB_API_KEY`
and any W&B overrides. For offline or disabled workers, set `WANDB_MODE` in
that secret instead. The worker writes W&B files to the output volume.

Each optimizer update logs loss, learning rate, targets, throughput and peak
memory under `train/`. Validation shares the corresponding optimizer step.

## Data

Each line of the input JSONL contains a complete conversation.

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

On the default 275M model, all 275,493,760 parameters train together, including the attention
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
  that same kernel in 128-token chunks with the configured head count.
  `delta.py` supplies its reverse-mode derivative in Python using built-in
  MLX matrix products and reductions. It saves FP32 states at chunk
  boundaries and reconstructs the intermediate updates during backpropagation.
  All Metal kernels come from MLX and MLX-LM.

## Modal GPU training

Run the [Modal launcher](../scripts/modal/train.py) from the repository root. The launcher
needs Python 3.12 and a few CPU packages. It works without MLX or local CUDA.

```sh
uv venv --python 3.12 runs/modal-env
source runs/modal-env/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" -e '.[modal]'
modal setup
hf auth login
python -m scripts.modal.train --plan-only --limit 8 --val-size 1
```

Use `--data PATH` for local JSONL to skip the gated dataset and HF login.
The preview loads the pinned tokenizer and prepares the split locally.
It does not launch a Modal job. Training sends the tokenized conversations
to Modal, so only use data you can process there.

**The following commands use paid GPU time.** Try a single update first,
then use a fresh output path for a full run.

```sh
python -m scripts.modal.train --limit 8 --val-size 1 --batch-size 2 --max-steps 1 --output runs/check
python -m scripts.modal.train --output runs/zero-modal
modal volume get dramatist-sft runs/zero-modal/epoch-3 runs/zero-modal/epoch-3
```

Outputs are directories in the `dramatist-sft` Modal Volume. Each epoch or
mid-epoch stop commits a standalone checkpoint in the same format as MLX.
Use a new local destination for the download. Checkpoints omit optimizer state.

The image caches the selected base model. The worker verifies the pinned
AllenAI Python, config and weight hashes before loading the model code.
It uses BF16, Flash Linear Attention for DeltaNet, PyTorch SDPA, and fused
AdamW with FP32 master weights, accumulated gradients and optimizer state.
Use `--size` on Modal or with local `dramatist train`. Local training also accepts
`--model PATH` in place of `--size` for an existing checkpoint.

The default is one A100-80GB. Set `DRAMATIST_GPU=H100` to switch GPUs.
Full SFT uses up to 16384 padded tokens per microbatch on 275M and 450M.
Larger models enable gradient checkpointing and default to one sequence
length per microbatch. Increase `--micro-tokens` to batch more windows
together or reduce it to save memory. It must cover at least one
`--max-length` window. Compare tokens/s and peak allocated memory after
the first few steps to exclude initial kernel compilation.

### Moving Castles LoRA

The Modal launcher adapts the [Zero SFT recipe in section 4.2](https://movingcastles.world/posts/zero#4-2-training)
to all five [Olmicro base models](https://huggingface.co/allenai/olmicro-275m-base).
Choose a size with `--size` and enable adapters with `--lora`. The default
size is 275M. Omit `--lora` for full SFT at the selected size.

| Size | Full SFT parameters | LoRA plus embeddings and head |
| --- | ---: | ---: |
| `275m` | 275,493,760 | 144,818,176 |
| `450m` | 454,166,976 | 182,501,376 |
| `810m` | 810,354,816 | 246,611,968 |
| `1.4b` | 1,422,110,720 | 321,847,296 |
| `2.7b` | 2,688,613,632 | 420,937,728 |

After the Modal setup above, preview the split locally, then launch a
paid run with a fresh output directory.

```sh
python -m scripts.modal.train --size 810m --lora --plan-only
python -m scripts.modal.train --size 810m --lora --output runs/zero-810m-lora
modal volume get dramatist-sft runs/zero-810m-lora/epoch-3 runs/zero-810m-lora/epoch-3
```

LoRA uses rank 64, alpha 128 and dropout 0.05. The input embeddings and
output head train in full. Adapters target Q, K, V and output projections
in both full attention and DeltaNet, plus the MLP gate, up and down projections.
DeltaNet's extra gates, convolution weights and norms stay frozen.

The default peak learning rate is 1e-3 for 450M LoRA and 5e-5 for all other
sizes. Use `--learning-rate` to override it. When resuming an older 450M LoRA
run, pass its original rate explicitly if it differs from 1e-3.

Other defaults are three epochs, 4096 tokens per pack, 16 packs per update,
5% warmup, cosine decay, BF16 and gradient checkpointing.
The trainer accumulates one pack at a time. Independent conversations
within a pack can require multiple padded microbatches. Raising
`--micro-tokens` above the sequence length allows batching across packs.
Each export merges the adapters into a standalone Olmicro checkpoint
without modifying the live training model.

### Validation and recovery on Modal

With `--val-size 300`, the trainer checks a fixed sample of 64 held-out
conversations every 20 optimizer steps. It includes all windows from each
sampled conversation. Full validation runs only after the last update of
each complete epoch. A flat or rising sample loss does not trigger it.
W&B records `validation/sample_loss` and `validation/loss`. These checks report loss without stopping training.

```sh
python -m scripts.modal.train --size 450m --lora --epochs 1 --character zero-rebuild --data runs/sft-repair/screened.jsonl \
  --val-size 300 --check-every 20 --check-size 64 --output runs/zero-repaired-450m-lora-checks
```

At each interval the trainer replaces `recovery.pt` on the volume with
the current FP32 trainable weights, AdamW state, random number generator
states, validation history and step. For 450M LoRA this takes about 2.2 GB.
If interrupted after a committed save, repeat the same command with
`--resume` and the same output path. The trainer verifies the dataset
digest and settings and replays the seeded shuffles to locate the next
batch. Updates after the last successful save will be repeated. A
completed run's merged checkpoint is separate from recovery state.

Use `--check-every 0` to disable intermediate saves and checks. With
`--val-size 0`, recovery saves still run but no validation is performed.
