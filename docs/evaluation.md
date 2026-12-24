# Evaluate a checkpoint

`dramatist evaluate` adapts the [Moving Castles control and harness](https://movingcastles.world/posts/zero#6-1-multi-turn-harness)
to Olmicro. Install `uv pip install -e '.[mlx]'` on Apple Silicon to run the
target locally. The default is a pinned
[community 275M Instruct checkpoint](https://huggingface.co/rishikksh20/olmicro-275M-sft-instruct/tree/c0fb500f6d4f2cc7d79be00eabed70b8527ba431)
trained from the same AllenAI base revision used here. Each conversation
starts with [the full Zero prompt](../characters/zero/control.md)
in the checkpoint's system role, with thinking disabled. The control
needs no Zero training data.

Preview the 250 cases without calling any models. This downloads a pinned
[PersonaHub](https://huggingface.co/datasets/proj-persona/PersonaHub) file
unless you pass `--personas /path/to/persona.jsonl` with one `{"persona":"..."}`
per line.

```sh
dramatist evaluate --plan-only
```

With `OPENROUTER_API_KEY` in the environment, try a small run first.
The second command runs the full plan created above. Omit `--resume` for
a fresh directory.

```sh
dramatist evaluate --conversations 4 --turns 2 --output runs/eval/control-pilot
dramatist evaluate --resume
```

The full run requests **4,000 partner messages and 250 transcript judgments**
before retries. These are billable by default. The partner uses Qwen3.6-27B
and the judge uses Qwen4-35B-A3B, both through OpenRouter.
[Partner model](https://openrouter.ai/qwen/qwen3.6-27b) ·
[Judge model](https://openrouter.ai/qwen/qwen4-35b-a3b)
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
  compare a later run with `--model runs/sft/epoch-3 --no-prompt --output runs/eval/sft`.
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
The [scenario scripts and scoring anchors](../partners/default/evaluation/strategies.json) are our
reconstruction. The blog omits the exact scripts, anchors and uptake formula.

## Score individual replies from saved conversations

Use `dramatist rescore` to evaluate Zero or zero-rebuild with the
[reply rubric](../configs/evaluation/reply-v2.md). It reads existing conversations
without running the partner or the checkpoint again. For fresh conversations,
use `dramatist evaluate --no-judge` first. The original transcript judge remains
available through `dramatist evaluate` for comparisons with previous runs.

```sh
dramatist rescore --source runs/eval/instruct --output runs/eval/instruct-v2 --plan-only
dramatist rescore --source runs/eval/instruct --output runs/eval/instruct-v2
```

The first command checks the saved records and writes a plan offline. The second
sends **one paid request per reply** plus a separate request for each proposed
break to OpenRouter. Set `OPENROUTER_API_KEY` or `JUDGE_API_KEY`. GPT-6 Luna is
the default. Use `--judge qwen/qwen4-35b-a3b` with a separate output directory
for Qwen. Each first-pass request includes the character reference and dialogue
through the target reply. Previous scores, case labels and subsequent turns are omitted.
For 250 chats of 16 turns expect 4,000 first-pass requests before retries.

The judge rates voice, worldview, agency, engagement, continuity, overall
fidelity, assistant register, mystical drift and factual consistency. Overall
fidelity is a separate rating. A flagged reply needs an exact quote within the
target text, a category and an explanation. A [second check](../configs/evaluation/confirm-break.md)
sees only the latest exchange, without the first judgment. Both calls must
identify the same category to count a break. The same judge performs both
checks, so shared errors are possible. Scores in `scores/` and `checks/` preserve
the two passes. The final conversation records set fidelity to zero on confirmed
breaks and factual consistency to zero on confirmed identity violations.
Otherwise the first-pass numeric ratings stand. Non-claims use null.

Repeat the same command to resume. Plans check input hashes, prompts, model
and schema before reusing saved scores. Use a fresh output when changing
these inputs. `summary.json` reports the original metrics plus dimension
means and counts by confirmed break category. The revised definition includes
explicit denials of being human, a man or a person. Compare checkpoints under
the same protocol. Keep these scores separate from transcript-level baselines.
