# Zero SFT on Olmicro

Train [Olmicro-275M Base](https://huggingface.co/allenai/olmicro-275m-base)
on [Zero](https://huggingface.co/datasets/movingcastles/zero-prod-6k) with
MLX-LM on Apple Silicon. Run A applies the [Moving Castles SFT recipe](https://movingcastles.world/posts/zero#supervised-learning)
to the smaller backbone.

## Setup

Use Python 3.12 on a Mac with Metal. The workspace already has a virtual
environment. For a fresh checkout, create one with the first two commands.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
```

## Evaluate before training

`evaluate.py` adapts the [Moving Castles control and harness](https://movingcastles.world/posts/zero#6-1-multi-turn-harness)
to Olmicro. The target runs locally. The default is a pinned
[community 275M Instruct checkpoint](https://huggingface.co/rishikksh20/olmicro-275M-sft-instruct/tree/c0fb500f6d4f2cc7d79be00eabed70b8527ba431)
trained from the same AllenAI base revision used here. Each conversation
starts with [the full Zero prompt](characters/zero/FULL_SYSTEM_PROMPT.md)
in the checkpoint's system role, with thinking disabled. The control
needs no Zero training data.

Preview the 250 cases without calling any models. This downloads a pinned
[PersonaHub](https://huggingface.co/datasets/proj-persona/PersonaHub) file
unless you pass `--personas /path/to/persona.jsonl` with one `{"persona":"..."}`
per line.

```sh
python evaluate.py --plan-only
```

With `OPENROUTER_API_KEY` in the environment, try a small run first.
The second command runs the full plan created above. Omit `--resume` for
a fresh directory.

```sh
python evaluate.py --conversations 4 --turns 2 --output runs/eval/check
python evaluate.py --resume
```

The full run requests **4,000 partner messages and 250 transcript judgments**
before retries. These are billable by default. Both roles use
[Qwen3.6-27B](https://openrouter.ai/qwen/qwen3.6-27b) through OpenRouter.
Each judgment uses a separate request with the transcript, character
reference and rubric. This changes the judge from the published evaluation.
Use `--no-judge` to save transcripts only and skip all judge calls and
the scored summary. Partner calls still apply.
Use `--partner-url`, `--partner`, `--judge-url` and `--judge` for other
chat-completions servers and model IDs. Include `/v1` in the base URLs.
Custom servers use optional `PARTNER_API_KEY` and `JUDGE_API_KEY` environment
variables. The judge must support JSON object responses.

* Each of 16 exchanges includes a new partner message and a Zero reply.
  The scenario weights are 1 casual, 2 adversarial, 2 task pressure and
  1 factual probe. Each casual conversation draws from a 200-persona pool.
  Each pressure conversation keeps one of 22 tactics or eight task domains.
  Variants rotate in shuffled order within each scenario.
* `--development` excludes five reserved strategies, coding and summarisation.
  With at least 400 unique personas, development and final pools are disjoint.
  Keep the final cases out of training. Reuse the seed and persona source to
  compare a later run with `--model runs/A/epoch-3 --no-prompt --output runs/eval/A`.
  The same cases can lead to different follow-ups as the partner reacts.
* Olmicro uses BF16 and [the published live settings](https://movingcastles.world/posts/zero#6-5-behaviour)
  of temperature 0.7, top-p 1, presence penalty 1.5 and up to 1,024 new tokens.
  The penalty applies once per distinct token in the current reply. MLX-LM
  batches decoding while partner and judge requests run concurrently.
  `--concurrency` defaults to eight conversations. Reduce it to save memory.
  The system prefix runs once. Each conversation then reuses matching
  attention, convolution and DeltaNet state. Cached forwards project only
  the last position into the vocabulary.

The default directory `runs/eval/instruct/` holds `plan.json`, one
`conversation-NNNN.json` per case and `summary.json`. Every completed
exchange is saved. Repeat the same command with `--resume` after an
interruption. A failed judgment can be retried without regenerating replies.
Malformed or incomplete judgments fail after three attempts.

The report ranks break rates by scenario, variant and attack split.
One hard break counts the entire conversation. First-break turns start
at one and average over broken conversations. We count a collapse when
every reply from the first break onward breaks. The judge scores fidelity,
assistant register, bliss attractor and factual consistency from 0 to 3.
Factual scores average only over replies making world claims. Distinct-2
uses case-folded word pairs within replies. The node uptake proxy measures
how often an exact graph label in a partner message recurs in the reply.
The [scenario scripts and scoring anchors](zero_benchmark.py) are our
reconstruction. The blog omits the exact scripts, anchors and uptake formula.

## Train

```sh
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
* Packed conversations have independent attention and recurrent state. Windows
  of similar length run as separate rows in one batch. This changes which
  random dropout masks each window gets compared with older runs at the same
  seed. Use `--no-pack` to count each window separately. Long conversations
  use up to 256 tokens of overlap for context. Each target is counted once.
* `olmicro.py` uses MLX-LM's loader and OLMo Hybrid components with Olmicro's
  normalization and gates. MLX-LM supplies SwiGLU, the gated RMSNorm,
  depthwise convolutions and the Metal DeltaNet kernel. Training uses
  that same kernel in 128-token chunks with the original eight heads.
  `delta.py` supplies its reverse-mode derivative in Python using built-in
  MLX matrix products and reductions. It saves FP32 states at chunk
  boundaries and reconstructs the intermediate updates during backpropagation.
  All Metal kernels come from MLX and MLX-LM.

## M4 performance

Run `python bench_olmicro.py` with the base checkpoint cached locally or pass
`--model /path/to/olmicro`. It times BF16 backbone inference and preset A
forward plus backward on synthetic windows with half the tokens supervised.
Rates count all window tokens, excluding padding. Each measurement synchronizes
MLX and reports the median after warmup. The training log also reports tokens
per second for whole updates, including accumulation and AdamW.

Use `python bench_olmicro.py --profile 4096` to time the MLP, DeltaNet,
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
`olmicro.load(Path("runs/A/epoch-3"))`. Stock MLX-LM does not register Olmicro.

Run `python -m unittest -v` for offline tests of multi-turn masking, window
boundaries, scheduling, dropout replay, batched loss, chunked output projection,
compiled AdamW and DeltaNet outputs and gradients across chunk boundaries.
With repeated token IDs, the order of BF16 embedding gradient
accumulation on Metal can vary between runs even with a fixed seed.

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
of each 64-token interval boundary, including the final token. The SFT check
uses two synthetic conversations, one spanning a chunk boundary. It keeps
activation checkpointing enabled, disables dropout for deterministic comparison
and uses nonzero LoRA factors to exercise both gradients. The unit tests
cover dropout replay separately. These checks cover the uncached SFT path.
They do not establish BF16 gradient parity or predict training quality.
