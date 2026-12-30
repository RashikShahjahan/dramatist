# Package layout

Start with the command's file in [dramatist/cli](../dramatist/cli). For example,
[`train.py`](../dramatist/cli/train.py) reads the options,
[`dataset.py`](../dramatist/training/dataset.py) packs conversations and
[`trainer.py`](../dramatist/training/trainer.py) runs the MLX training loop.

| Package under `dramatist/` | Responsibility |
| --- | --- |
| `simulation` | Graph walks, mood, embeddings, Pydantic AI agents and persona or environment Partners |
| `data` | Plan, generate, checkpoint, export, filter and review episodes |
| `models/olmicro` | MLX model, DeltaNet and batched inference |
| `training` | Pack conversations, train on MLX or CUDA and export checkpoints |
| `rl` | Harvest development prompts, sample and score replies, update LoRA with GRPO |
| `evaluation` | Sample scenarios, run conversations, judge and aggregate scores |
| `interpretability` | Measure residuals, compare directions and steer the base model |
| `chat` | Load checkpoints and stream local or remote replies |
| `common` | Resolve profiles, save records and call chat endpoints |

Character and partner files live under `characters/` and `partners/`.
`configs/defaults.json` selects the default profiles. Experiment settings
live under `configs/generation/`, `configs/evaluation/`, `configs/training/` and `configs/rl/`.
The two fixed question sets live in `configs/interpretability/questions.json`.

Run [Modal launchers](../scripts/modal) from the checkout. For example,
`python -m scripts.modal.train --help` lists GPU training options. [Zero studies](../experiments/zero)
keep their scripts, frozen inputs (`rl/`) and reports (`docs/`) together.
They depend on archived runs. The [introductory example](../README.md) works
with newly generated data.

New generation and evaluation plans include both profile identifiers and
SHA-256 hashes of their Markdown, JSON and Python inputs. Resume checks the saved
plan before contacting a model. Older plans use the default profiles and
the fields recorded by the previous scripts. Filtering replays the character
recorded in the plan and verifies the recorded character hashes.
