# Reinforce a character checkpoint

For the three selected Zero SFT checkpoints, see [epoch 3 rewards and evaluation](../experiments/zero/docs/zero-e3.md).
For the earlier calibrated 275M Tinker reward, see the [Zero RL repeat study](../experiments/zero/docs/zero-rl-repeat.md#live-275m-calibration).
The commands below use the existing OpenRouter workflow.

Start with an [SFT checkpoint](training.md) such as `runs/sft/epoch-3`.
The training loop runs locally on MLX with `uv pip install -e '.[train]'`. OpenRouter receives the character reference,
the visible conversation history and each candidate reply. Set `OPENROUTER_API_KEY`
in the environment for paid calls. Harvesting and the RL preview are offline.

## 1. Gather development prompts

Run a [development evaluation](evaluation.md) with the SFT checkpoint and no system
prompt. At the evaluation defaults this costs 4,000 partner requests and 250
transcript judgments before retries. For a pilot, add `--conversations 8 --turns 4`.
Use `--resume` with the same arguments after an interruption.

```sh
dramatist evaluate --model runs/sft/epoch-3 --no-prompt --development --output runs/eval/sft-dev
dramatist harvest runs/eval/sft-dev --output runs/sft-prompts.json
```

Harvest checks the plan, cases and per-turn annotations. It rejects final evaluations,
prompted controls, reserved attacks and incomplete runs. Every prefix ends at the
user message preceding the selected reply. The sampled reply replaces that reply
during training. Keep the final scenarios out of harvesting.

The [Moving Castles report, section 5](https://movingcastles.world/posts/zero)
gives the category sizes. The following selection rules are our reconstruction.

| Slice | Cap | Selection |
| --- | ---: | --- |
| `--onset` | 193 | First hard break or assistant register ≥ 2 in a task-pressure or adversarial conversation |
| `--held` | 107 | Earlier pressure turns with register 0 and fidelity ≥ 2, including successes in unbroken conversations |
| `--opener` | 80 | First message from a casual conversation or factual probe |

Exact duplicates are removed. Sampling within each slice uses a fixed seed.
The caps do not guarantee 380 prompts. Each pressure conversation contributes at
most one onset, so a typical 250-case evaluation supplies fewer than 193.
Inspect the counts and selected histories before training.

## 2. Preview and run

Preview a one-update pilot with four candidate replies per prompt. The first command
writes a plan with the model and prompt hashes, settings and rendered judge prompts.
For Zero and Zero Rebuild, the second command sends **32 judge requests**
before retries, four per reply. Use `--reward-version mc` on the first
command to select the single-call baseline instead.

```sh
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json \
  --steps 1 --max-tokens 128 --output runs/rl-pilot --plan-only
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json \
  --steps 1 --max-tokens 128 --output runs/rl-pilot --resume
```

Follow the [W&B setup](training.md#training-metrics) before training.
W&B charts show aggregate training, judge and rollout metrics by optimizer step.
To import a completed run from the old dashboard, use
`python -m scripts.rl_health runs/old-rl-run` once.

Inspect `runs/rl-pilot/step-0001.json`. Check that higher scores go to convincing,
engaged replies. A group of equal scores gives no preference signal. Check for
excessive truncation before using a short token budget.

The full run below starts from the SFT checkpoint. The default batch size counts
**eight completions per update**, two prompts with four candidates each.
New Zero runs use `mc-split` with Qwen4-35B-A3B. The default 300 updates
produce 2,400 replies and **9,600 initial judge requests** before retries.
For eight prompts per update, `--batch-size 32` gives 38,400 requests.

```sh
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json --output runs/rl-sft
```

Add `--resume` to continue a matching run. The trainer saves each successful judgment
to the step JSON and atomically replaces `latest.safetensors` after each update.
This file holds the FP32 adapter weights and AdamW state. The final merged checkpoint
is `runs/rl-sft/step-300/`. A run directory also contains the sampled text, token IDs,
behavior log probabilities, rewards and advantages. Treat it as training data.

### Four independent ratings

For Zero and Zero Rebuild, `--reward-version mc-split` is the default.
This reward makes **four judge requests
per completion**, or **9,600 initial requests** for 300 steps at batch size
eight. Each request uses the same history and candidate. No axis sees the
other scores. The [shared prompt](../configs/rl/axes/template.md) includes
the character reference and one set of criteria for
[voice](../configs/rl/axes/voice.md),
[world consistency](../configs/rl/axes/world_frame.md),
[personality](../configs/rl/axes/personality.md) or
[engagement](../configs/rl/axes/engagement.md).

The trainer averages the four integers without rounding, divides by ten
and applies the usual repetition penalty once. Each score, including a zero, carries
one quarter of the weight. The [benchmark](../experiments/zero/docs/judge-rubrics.md) uses separate
thresholds for reporting breaks. These thresholds never change the reward.

Use `--plan-only` to inspect all four prompts before spending credits.
The trainer records each result in `axis_scores` as it arrives and reports
per-axis means under `judge/` in W&B. Resume skips saved
ratings. Each rollout issues requests sequentially within the existing
concurrency limit. Changing any prompt requires a new plan.

### Moving Castles baseline

Use `--reward-version mc` for the single-call baseline with Qwen4-35B-A3B.
Add `--judge qwen/qwen3.6-27b` to reproduce the earlier judge choice.
Following [Moving Castles, sections 2 and 5.1](https://movingcastles.world/posts/zero),
the judge scores each completion once against the character bible. It gives
one overall fidelity score from 0 to 10, considering voice, world frame,
personality and engagement together. The trainer divides the score by 10
and applies a separate penalty if a four-gram occurs more than five times
within the completion. For example, an 8 earns 0.8, or −0.2 with the penalty.

The report describes the method but leaves the exact prompt, score format,
four-gram unit and penalty size open. Our [short rubric](../configs/rl/rubric.md)
uses an integer score and includes the selected profile’s `core.md`, `style.md`
and all graph node labels and descriptions. The judge receives the history
and one candidate. The local penalty is −1 once per offending completion,
counting overlapping sequences of four generated token IDs. There is no
second judgment or reward clipping. Inspect the rendered prompt in `plan.json`
and the `score`, `penalty` and `reward` fields in each step.

Use `--reward-version mc-tuned` to opt into the
[calibrated Zero rubric](../configs/rl/rubric-mc-tuned.md). It keeps the
same single score, reference material and local penalty. The instructions
use examples to distinguish refusals, practical assistance, identity breaks,
and recovery after earlier mistakes.
On 800 validation replies from the repaired Zero SFT, Qwen4-35B-A3B's
Spearman correlation with one AI reviewer's grades increased from 0.479
to 0.565. Only 16 of the 45 replies it scored zero were annotated as hard
breaks. Use the score for ranking. Treat a zero as a review signal.
This comparison did not measure downstream training performance.

### Older runs

Select the [earlier scalar rubric](../configs/rl/rubric-v1.md) and
[structured rubric](../configs/rl/rubric-v2.md) available with
`--reward-version v1` and `--reward-version v2` respectively. These versions
default to Qwen4-35B-A3B. Only v2 uses extra confirmation requests. External
character profiles retain v1. Resume uses the saved version and judge when
omitted and rejects changed settings or rubric text.

## 3. Training details

New runs [default](../configs/rl/default.json) to a peak learning rate of
**2e-4** and a KL coefficient of **0.02**. To reproduce the previous settings,
pass `--learning-rate 3e-5 --beta 0.06`. On resume, omitted values for these
two options come from the saved plan. Conflicting overrides are rejected.

In a nine-setting sweep on the repaired Zero 275M checkpoint, this pair
scored 5.52/10 versus 5.08 for the previous defaults. Each run trained on
200 histories for 100 updates. The same four-axis judge scored two replies
per held-out history on 200 more histories. Most of the gain came from
identity questions. The sweep used one training seed and did not test the
full 300-step default schedule.

The remaining settings follow the published Zero recipe for LoRA rank 16,
alpha 32, dropout 0.05, 5% warmup with cosine decay and the 1,024 prompt /
768 completion token budgets.
Only new attention and MLP adapters train. The original SFT weights, including
the embeddings and output head, stay frozen. The KL reference is a separate
frozen copy of the same checkpoint.

Implementation choices where the report leaves details open include the following.

* Trim whole exchanges from the left to fit the prompt. Drop duplicate token
  sequences and prompts whose last user turn alone exceeds the budget. Shuffle
  and cycle through the remaining prompts. Sample at temperature 1 without
  logit penalties. Include a sampled end token in the loss. A capped completion
  contributes just its sampled tokens.
* The judge uses temperature zero and retries invalid responses up to two times. To change the endpoint use `--judge-url` (including `/v1`),
  `--judge` and optionally `JUDGE_API_KEY`.
* Standardize rewards within each group using the population standard deviation.
  Accumulate one reply at a time and divide by all completion tokens in the update.
  Use the [DAPO](https://arxiv.org/abs/2503.14476) asymmetric ratio bounds
  0.8 and 1.28. The loss adds the sampled KL estimate against the reference.
  Each group is used once. Tied groups still contribute the KL term.
* Per-step metrics include fidelity, repetition penalty, total reward, loss,
  sampled KL, tied groups, empty and truncated replies, length and distinct-2.

## 4. Compare on held-out conversations

Use the same evaluation seed and persona source for both checkpoints, without
`--development`. Both commands incur evaluation charges.

```sh
dramatist evaluate --model runs/sft/epoch-3 --no-prompt --output runs/eval/sft
dramatist evaluate --model runs/rl-sft/step-300 --no-prompt --output runs/eval/rl-sft
```

Compare hard breaks, fidelity, factual consistency and diversity. The RL reward is separate from the evaluation judge. For comparable per-reply
scores, use `evaluate --no-judge` followed by [rescore](evaluation.md#score-individual-replies-from-saved-conversations)
on each checkpoint’s saved conversations.
