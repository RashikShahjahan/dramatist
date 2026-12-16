# Reinforce a character checkpoint

Start with an [SFT checkpoint](training.md) such as `runs/sft/epoch-3`.
The training loop runs locally on MLX. OpenRouter receives the character reference,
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
writes a plan with the model and prompt hashes, settings and rendered judge rubric.
The second command runs it and incurs up to eight initial judge requests plus retries.

```sh
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json \
  --steps 1 --max-tokens 128 --output runs/rl-pilot --plan-only
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json \
  --steps 1 --max-tokens 128 --output runs/rl-pilot --resume
```

Inspect `runs/rl-pilot/step-0001.json`. Check that higher scores go to convincing,
engaged replies. A group of equal scores gives no preference signal. Check for
excessive truncation before using a short token budget.

The full run below starts from the SFT checkpoint. The default batch size counts
**eight completions per update**, two prompts with four candidates each. That is
**2,400 reward requests** across 300 updates before retries. For eight prompts
per update use `--batch-size 32`, which costs 9,600 requests before retries.

```sh
dramatist reinforce --model runs/sft/epoch-3 --prompts runs/sft-prompts.json --output runs/rl-sft
```

Add `--resume` to continue a matching run. The trainer saves each successful judgment
to the step JSON and atomically replaces `latest.safetensors` after each update.
This file holds the FP32 adapter weights and AdamW state. The final merged checkpoint
is `runs/rl-sft/step-300/`. A run directory also contains the sampled text, token IDs,
behavior log probabilities, rewards, advantages and metrics. Treat it as training data.

## 3. Training details

[Defaults](../configs/rl/default.json) follow the published Zero settings for
LoRA rank 16, alpha 32, dropout 0.05, learning rate 3e-5, 5% warmup with cosine
decay, KL coefficient 0.06 and the 1,024 prompt / 768 completion token budgets.
Only new attention and MLP adapters train. The original SFT weights, including
the embeddings and output head, stay frozen. The KL reference is a separate
frozen copy of the same checkpoint.

Implementation choices where the report leaves details open include the following.

* Trim whole exchanges from the left to fit the prompt. Drop duplicate token
  sequences and prompts whose last user turn alone exceeds the budget. Shuffle
  and cycle through the remaining prompts. Sample at temperature 1 without
  logit penalties. Include a sampled end token in the loss. A capped completion
  contributes just its sampled tokens.
* Qwen4-35B-A3B assigns one integer from 0 to 10 using the
  [reward rubric](../configs/rl/rubric.md), populated with the character's
  `control.md` and `evaluation/facts.md`. The reward is the score divided by 10,
  minus 1 if a four-token sequence occurs at least six times. No other penalties
  are applied. The judge uses temperature zero and retries invalid responses
  up to two times. To change the endpoint use `--judge-url` (including `/v1`),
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

Compare hard breaks, fidelity, factual consistency and diversity. Because Qwen4
also scores evaluation transcripts by default, check a blind sample with a human
or another judge before attributing gains to better character behavior.
