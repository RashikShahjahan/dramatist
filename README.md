# Dramatist

Simulate characters, generate and filter conversations, train an Olmicro model and evaluate it against a character profile. The bundled example is Zero.

Train [Olmicro-275M Base](https://huggingface.co/allenai/olmicro-275m-base)
on [Zero](https://huggingface.co/datasets/movingcastles/zero-prod-6k) with
MLX-LM on Apple Silicon. Run A applies the [Moving Castles SFT recipe](https://movingcastles.world/posts/zero#supervised-learning)
to the smaller backbone.

## Setup

Use Python 3.12 on a Mac with Metal. For a fresh checkout, run

```sh
uv venv --python 3.12
uv pip install -e .
source .venv/bin/activate
```

## Start here

```sh
dramatist simulate --character zero --keywords-only "Who signed below the date?"
dramatist generate --character zero --partner-profile default --plan-only --output runs/pilot
dramatist evaluate --character zero --plan-only --output runs/eval/check
```

Preview plans can download PersonaHub. Use `--personas FILE` for a local source.
**Running generation or evaluation without `--plan-only` can incur API charges.**
Use the same arguments with `--resume` to continue a preview.
Filtering sends uncached character replies to OpenRouter for paid marker checks.
Reinforcement learning sends each sampled reply and its history to a paid
reward judge by default. Use `dramatist reinforce --plan-only` to preview the cost in requests.

| Task | Guide |
| --- | --- |
| Add a character or partner | [Character files](docs/creating-characters.md) · [Partner files](partners/default/README.md) |
| Inspect Zero and generate conversations | [Simulation and generation](docs/generation.md) |
| Review and filter a run | [Corpus filtering](docs/filtering.md) |
| Measure character fidelity | [Evaluation](docs/evaluation.md) |
| Train a checkpoint | [Training and presets](docs/training.md) |
| Reinforce an SFT checkpoint | [Harvest prompts and run GRPO](docs/reinforcement.md) |
| Compare prompting and training | [Mechanistic interpretability and steering](docs/interpretability.md) |
| Benchmark or verify the MLX port | [Performance and tests](docs/performance.md) |

## Development

See the [package layout](docs/architecture.md). Run `python -m unittest -v`
on a Mac with Metal. The tests run offline. `python -m dramatist` also works
from the checkout with dependencies installed.
