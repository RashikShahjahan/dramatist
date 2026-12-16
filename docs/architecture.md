# Package layout

The CLI in `dramatist/cli/` loads only the requested command. The verifier
uses a separate uv environment so training does not need PyTorch.

| Package under `dramatist/` | Responsibility |
| --- | --- |
| `simulation` | Graph walks, mood, embeddings and partner prompts |
| `data` | Plan and generate conversations, export, filter and review them |
| `models/olmicro` | MLX model, DeltaNet and batched inference |
| `training` | Pack conversations, fine-tune all parameters and export checkpoints |
| `rl` | Harvest development prompts, sample and score replies, update LoRA with GRPO |
| `evaluation` | Sample scenarios, run conversations, judge and aggregate scores |
| `interpretability` | Measure residuals, compare directions and steer the base model |
| `common` | Resolve profiles, save records and call chat endpoints |

Character and partner files live under `characters/` and `partners/`.
`configs/defaults.json` selects the default profiles. Experiment settings
live under `configs/generation/`, `configs/evaluation/`, `configs/training/` and `configs/rl/`.
The two fixed question sets live in `configs/interpretability/questions.json`.

New generation and evaluation plans include both profile identifiers and
SHA-256 hashes of their Markdown and JSON inputs. Resume checks the saved
plan before contacting a model. Older plans use the default profiles and
the fields recorded by the previous scripts. Filtering replays the character
recorded in the plan and verifies the recorded character hashes.
