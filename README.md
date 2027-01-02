# Dramatist

Generate character dialogue or environment actions, fine-tune [Olmicro](https://huggingface.co/allenai/olmicro-275m-base),
then evaluate the checkpoint and inspect how training changed its activations.
[OpenZero](https://huggingface.co/collections/Rashik24/openzero-6b3415c572e3157c7514d158)
is a character research project within Dramatist. Explore the three supervised
models alongside Moving Castles Zero in the [public playground](https://huggingface.co/spaces/Rashik24/OpenZero-Playground).
The example below uses [Zero](characters/zero/README.md) and the 275M base model.

## Setup

From the repository root, use Python 3.12 and uv.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[train,interpret]'
dramatist --help
```

The full example requires Apple Silicon with Metal. For generation, filtering,
rescoring and plan previews alone, use `uv pip install -e .`. For GPU training,
see [Modal setup](docs/training.md#modal-gpu-training).

## 1. [Generate](docs/generation.md#generate-new-training-conversations) and [filter](docs/filtering.md)

Each character needs `core.md`, `style.md` and `graph.json`. Zero uses a
conversational Partner. The [character guide](docs/creating-characters.md)
also covers optional Pydantic AI tools and environment inputs.

```sh
dramatist generate --character zero --plan-only --output runs/pilot
```

Inspect `runs/pilot/plan.json`. Previews can download PersonaHub. Use
`--personas FILE` for local data. **The next two commands send dialogue to
OpenRouter and can incur charges.** Set `OPENROUTER_API_KEY` in your shell first.

```sh
dramatist generate --character zero --resume --output runs/pilot
dramatist filter runs/pilot
```

Check `runs/pilot/filtered/review.html`. This pilot generates one conversation.
If filtering keeps none, generate more in a fresh directory or use your own JSONL.

## 2. [Train](docs/training.md)

```sh
WANDB_MODE=disabled dramatist train --data runs/pilot/filtered/train.jsonl \
  --epochs 1 --output runs/sft
```

This smoke test downloads the base weights and saves `runs/sft/epoch-1`.
Omit `--data` to use the [gated Zero dataset](https://huggingface.co/datasets/movingcastles/zero-prod-6k)
after obtaining access.

## 3. [Evaluate](docs/evaluation.md)

```sh
dramatist evaluate --model runs/sft/epoch-1 --no-prompt \
  --conversations 4 --turns 2 --output runs/eval/sft-pilot --plan-only
```

Replace `--plan-only` with `--resume` to run the saved cases. The target runs
locally. The partner and judge make **12 paid requests** before retries.
Read `runs/eval/sft-pilot/summary.json` for break rates and fidelity scores.

The [three OpenZero epoch-3 SFTs](https://huggingface.co/Rashik24/OpenZero-SFT-Epoch3),
[training dataset](https://huggingface.co/datasets/Rashik24/OpenZero-SFT-6K)
and [Petri-Bloom evaluation](https://huggingface.co/datasets/Rashik24/OpenZero-Petri-Bloom)
are public. Compare them with original Zero in the [playground](docs/zero-serving.md)
or review the [audit protocol](docs/zero-audit.md).

## 4. [Compare training and prompting](docs/interpretability.md)

```sh
dramatist interpret prepare
dramatist interpret extract --sft runs/sft/epoch-1
dramatist interpret analyze
dramatist interpret steer
```

Open `runs/interpret/zero/report.html`. These stages run locally without a judge.
For the prompt-only baseline, omit `--sft runs/sft/epoch-1`.

## Further reading

[One](experiments/one/README.md) is a text-only character that starts with an
empty memory graph. Its [continuous SFT pipeline](experiments/one/README.md#continuous-sft-collection)
collects and filters 64K windows for [Mac training](experiments/one/README.md#train-on-apple-silicon).
The short runner defaults to 50 thoughts.
Each thought can stand alone, search the web or visit a numbered
destination from current links, recent experience or recalled memories.

[Character files](docs/creating-characters.md) · [Partner files](partners/default/README.md) ·
[Reinforcement learning](docs/reinforcement.md) · [Chat and playground](docs/chat.md) ·
[Zero studies](experiments/zero/docs/zero-e3.md) · [Package layout](docs/architecture.md) ·
[Performance and tests](docs/performance.md)
