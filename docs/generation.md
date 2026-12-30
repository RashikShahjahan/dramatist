# Generate Zero's pretraining data

This adapts [Synthetic Persona Pretraining](https://modelraising.ai/spp/)
to the [Zero constitution](../characters/zero/constitution.md) and the
[GPT-4 TinyStories V2 training file](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-train.txt).
The pretraining document supplies the situation. Graph walks and SFT
conversations stay out of the pipeline. See the [reading guide](zero-constitution.md).

## Plan ten annotations

From the repository root, prepare 100 stories with a budget of ten reflections.
Planning starts no model workers. Omit `--source` to download and verify the
2.23 GB training file on first use. The official validation file stays untouched.
A local UTF-8 extract must contain complete stories separated by `<|endoftext|>`.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-spp-example \
  --source /path/to/TinyStoriesV2-GPT4-train.txt --limit 100 --attempts 5 --plan-only
```

## Model routing

Every stage runs in a fresh context. The generator uses low reasoning
effort and these fixed models and prompts.

| Stage | Model | What it sees |
| --- | --- | --- |
| [Focus classification](../characters/zero/classifier-sol-focus.md) | `gpt-6.2-sol` | Every eligible prefix and the constitution with reading cues |
| [Article verification](../characters/zero/article-verifier.md) | `gpt-6.3-astra` | Only flagged prefixes, with the constitution and reading cues. Sol's proposed IDs are hidden. |
| [Precision for relevant passages](../characters/zero/reflection-writer-sol-precision.md) or [Cadence for ordinary passages](../characters/zero/reflection-writer-sol-cadence.md) | `gpt-6.2-sol` | Selected prefix, final suggested articles, character references and any retry hint |
| [Blind review](../characters/zero/reflection-judge.md) | `gpt-6.3-astra` | Prefix, first-person and third-person reflections with inline tags, character references and scoring rubric |

The [Sol classifier trial](zero-sol-classifier-trial.md) found that Focus
reduced Astra's review volume at some cost to recall. The
[Sol writer trial](zero-sol-writer-trial.md) found that Cadence reduced
repeated openings at a small cost to first-draft acceptance. Generation
uses one verifier and a separate judge for each applicable item.

Earlier trials cover [Luna classification](zero-classifier-trial.md),
[relevant reflections](zero-luna-trial.md) and
[ordinary reflections](zero-luna-ordinary.md).

## Dispatch and resume

The default `--dispatch codex` runs isolated `codex exec` workers. It
requires an authenticated Codex CLI with access to both named models.
The workers use a temporary directory, read-only sandbox and structured
JSON output. Each call gets a new context. Story text travels over stdin.
The CLI runs with user configuration ignored, apps and shell tools disabled
and web search off. Credentials come from the local Codex login. Model or
CLI failures stop the run. There is no Inkling or API fallback.

After the planning step above, the following command starts model calls.
The first stage sends every eligible prefix to Sol.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-spp-example --resume
```

For native Codex chat subagents, add `--dispatch handoff` when creating
the plan. This option persists on resume. Python writes requests to
`jobs/STAGE/HASH/request.txt` and a JSON array of pending subagent
arguments to `pending.json` in the output directory. Each entry specifies
the model, reasoning effort, fresh context, task name and instructions.
The coordinating Codex session dispatches those entries with
`spawn_agent`, subject to its concurrency limit. Each subagent reads only
its request and writes the requested JSON object to the neighboring
`response.json`. The coordinator reruns the same resume command after
each wave. Python consumes completed responses, checks IDs, and queues
the next tasks. Missing responses leave jobs pending without consuming
a retry. An empty pending array signals that export can finish. Python
does not start chat subagents directly in this mode.

Omitting both mode flags plans and runs. Defaults are 4,150 documents,
an annotation attempt on 10% rounded to the nearest document, four
failures per item and up to three concurrent CLI workers. Use
`--annotations N` for a fixed attempt count, or zero for a source-only
baseline with no model calls. Classification and verification each use
up to 20 prefixes per request. Writing and review use up to 10 items per
request by default. Use `--batch-size` to change this within 1–16.
The generator groups selected stories by split and final classification.

`--writer PATH` overrides both writers on a new plan. An explicit
`--ordinary-writer PATH` takes precedence for ordinary passages. The plan
stores prompts, model routing, dispatch mode and input hashes. Use a fresh
output directory for `zero-sol-astra-v1` when switching from Luna or Inkling.

## Selection and review

1. Sample documents without replacement, deduplicate normalized text and
   split by story into train, validation and test in an 80/10/10 ratio.
   Draw a pause with density rising over the first fifth, then constant.
   Snap to the closest interior sentence boundary by character offset.
   Stories without one remain in the source corpus. Every model sees
   only the prefix. The continuation is hidden.
2. Sol suggests up to two articles. An empty list goes directly to the
   ordinary pool. Astra independently labels each positive passage.
   Its answer can confirm, replace or clear the suggestions. Clearing
   puts the passage in the ordinary pool. Invalid results are retried.
   Exhaustion stops the run for resume. Only after verification does the
   sampler draw half from each pool where possible, filling a shortfall
   from the other pool. Individual split proportions can vary.
3. Sol writes a factual note, a private first-person thought and the same
   judgment in third person. All three must use matching inline article
   IDs. The verified IDs are suggestions. The writer may disagree, and
   the final judge checks the actual citations. Routine moments can go
   uncited. The prompts and [article cues](../characters/zero/annotation-guidelines.md)
   adapt [SPP Appendix H](https://arxiv.org/html/2608.13482v1#A8) and
   [Appendix I.2](https://arxiv.org/html/2608.13482v1#A9.SS2).
4. Validate format, citations, voice constraints and duplicate openings.
   A separate Astra judge grades both voices on relevance, specificity,
   grounding and voice. It never gets the factual note, proposed or
   verified article lists, writer identity or retry hints. Require a
   mean of at least 4/5 over all eight scores and no score below 3.
   A low score goes back to Sol. A malformed score retries the judge.

## Files and training

Use one process per directory. Start a new directory for new settings or
code. The plan fixes inputs and batch membership. Separate `classification/`
and `verification/` checkpoints retain per-stage labels. `selection.json`
records counts, corrections, dismissals and selected IDs.
Completed generation stages are checkpointed. Repeating `--resume` on a
complete run re-exports locally. usage.jsonl records model calls and retries.

- samples.jsonl contains accepted prefixes, factual notes, both cited voices,
  Sol's `proposed_articles`, the post-verification `classifier_articles`,
  actual cited `articles` and scores. The `reflection` field is the
  first-person thought with citations stripped. rejected.jsonl holds exhausted attempts
  and the last scored candidate when one exists.
  A rejected reflection never removes its source story.
- Each split JSONL contains the complete stories. In *.streams.jsonl,
  train only on `target`, masking `context`. Each document has `<doc>` as
  context and the full story plus `<end>` as target. Each accepted thought
  adds an independent sequence with `<doc>`, the prefix and `<zero>` as
  context, followed by the first-person thought and `<end>` as target.
  Keep attention separate across sequences. This recomputes the prefix
  but scores it once and prevents any thought from affecting the original
  continuation. Citations, scores and third-person text stay out of loss.
- Pass `--tokenizer PATH` with a local student tokenizer JSON containing
  atomic markers to count targets and measure reflection token share in
  summary.json. Document percentages and token percentages differ.

# Inspect Zero's character simulator

```sh
dramatist simulate "Who signed below the date?" "What does the turtle look like?"
dramatist simulate --show-config
```

Each argument is a partner message in one conversation. The simulator prints
the graph walk, mood, length target and private prompt for the character
teacher. The first run downloads a pinned MiniLM encoder for local inference.
Use `--keywords-only` for an offline diagnostic without the encoder. See the
[character guide](../characters/zero/README.md#running-the-simulator) for JSON
traces, transcript replay and calibration. The evaluation control below
continues to use its fixed system prompt.

## Generate new training conversations

For three-file profiles, Pydantic AI tools and environments, see
[Create a character](creating-characters.md). This section covers Zero and
the default persona Partner.

If you already created `runs/pilot` in the [quickstart](../README.md), skip
to inspecting the plan. Otherwise, preview the partner's motivation and both
teacher models for one conversation. This uses the pinned PersonaHub file
and makes no teacher calls.

```sh
dramatist generate --plan-only --output runs/pilot
```

Inspect `runs/pilot/plan.json`. With `OPENROUTER_API_KEY` set, the following
command starts the plan or continues it after an interruption. **This is
billable**. Each conversation needs one goal request and 10–40 message
requests before retries.

```sh
dramatist generate --resume --output runs/pilot
```

The [partner simulator](../dramatist/simulation/partner.py) follows [Moving Castles §3.1.1](https://movingcastles.world/posts/zero#3-1-1-partner-simulator).
The partner teacher turns a persona, attitude and goal seed into a specific
goal once. Its fixed system prompt includes the persona, attitude and goal.
The seed stays private. The partner opens the conversation and sees its own
messages as assistant history. Zero receives only the public conversation
and his current character prompt.

* The [dataset card](https://huggingface.co/datasets/movingcastles/zero-prod-6k#generation)
  supplies seed 60704, the independent teacher weights, a 15% chance of a
  bare opener, temperature 1 and a 2,048-token cap. We sample 5–20 complete
  exchanges uniformly. A bare opener asks for a greeting or presence check.
  We reconstructed the prompts, [30 attitudes](../partners/default/attitudes.json)
  and [50 goal seeds](../partners/default/goals.json). We use OpenRouter model IDs,
  so providers and snapshots can differ from the original run.
* Use `--conversations 100` for a larger pilot and `--concurrency` to change
  the number in flight. Each teacher stays fixed within a conversation.
  Override either pool with `--partner MODEL` or `--character-model MODEL`.
  Custom chat-completions servers take `--partner-url` and `--character-url`
  including `/v1`, with optional `PARTNER_API_KEY` and `CHARACTER_API_KEY`.
* The training pool samples up to 10,000 distinct personas after excluding
  both evaluation pools for `--eval-seed 42`. Match this to the benchmark
  seed. A local `--personas FILE` with 400 or fewer unique entries is used
  in full and should be separate from evaluation. Use `--character-config`
  for simulator settings or `--keywords-only` for a diagnostic.
* Repeat the same settings with `--resume`. Each `conversation-NNNN.json`
  saves the goal, sampled inputs, public messages and latest character
  state after each request. The seed reproduces the plan. Teacher text can
  vary. Once all cases finish, `train.jsonl` contains only alternating user
  and assistant messages. Keep the plan and conversation files alongside
  this raw export for analysis.

## Compare Mistral 5 teachers

Preview Nano and Flash as Zero with the same partner model, personas,
attitudes, goal seeds and exchange counts. Each model gets its own run.

```sh
for model in nano flash; do
  dramatist generate --character zero-rebuild --seed 60707 --conversations 16 \
    --partner deepseek/deepseek-v4.1-flash-1214 \
    --character-model "mistralai/mistral-5-$model" \
    --output "runs/zero-mistral-$model" --plan-only
done
```

Replace `--plan-only` with `--resume` for billable generation. Each run
generates its own goals and dialogue, so the wording can diverge from
the first message. To test Mistral as the partner, put the Mistral ID in
`--partner`, fix `--character-model` and choose fresh output directories.

Both Mistral 5 models require reasoning on OpenRouter. Dramatist requests
low effort and excludes reasoning from the returned text. Reasoning still
uses part of the initial 2,048-token budget. If a Mistral 5 teacher hits
that limit, generation doubles the budget for the next attempt, up to
8,192 tokens. Retries can increase cost. Only complete replies are saved.
If retries run out, repeat the command with `--resume`.
