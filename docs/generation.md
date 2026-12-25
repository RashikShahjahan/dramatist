# Generate Zero's pretraining data

This adapts [Synthetic Persona Pretraining](https://modelraising.ai/spp/)
to the [Zero constitution](../characters/zero/constitution.md) and the
[GPT-4 TinyStories V2 training file](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-train.txt).
The pretraining document supplies the situation. Graph walks and SFT
conversations stay out of the pipeline. See the [reading guide](zero-constitution.md).

## Plan ten annotations

From the repository root, prepare 100 stories with a budget of ten reflections.
Planning makes no Tinker calls. Omit `--source` to download and verify the
2.23 GB training file on first use. The official validation file stays untouched.
A local UTF-8 extract must contain complete stories separated by `<|endoftext|>`.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-spp-example \
  --source /path/to/TinyStoriesV2-GPT4-train.txt --limit 100 --attempts 5 --plan-only
```

For generation, install the inkling extra and configure Tinker credentials.
This step **sends every eligible prefix to Tinker for classification**.
It uses `thinkingmachines/Inkling-2-Mini:peft:65536:free` for classification,
writing and review. There is no paid fallback.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-spp-example --resume
```

Omitting both mode flags plans and runs. Default settings sample 4,150
documents, attempt annotations on 10% rounded to the nearest document,
allow four failures per item and run four concurrent requests. Use
`--annotations N` for an exact attempt count or zero for a source-only
baseline with no Tinker calls. Each writer and review request has one item
by default. Use `--batch-size` to group planned stories within splits.
Classification groups up to six prefixes per request independently.

To use the tuned prompt on ordinary passages, add
`--ordinary-writer characters/zero/reflection-writer-inkling-v7.md` to a new
plan. Relevant passages retain the default writer. To override the writer
for both groups use `--writer PATH`. An ordinary override takes precedence.
The plan stores these instructions and reuses them on resume. The constitution,
classifier and reviewer stay fixed. See the [prompt trials](inkling-trials.md).

## Selection and review

1. Sample documents without replacement, deduplicate normalized text and
   split by story into train, validation and test in an 80/10/10 ratio.
   Draw a pause with density rising over the first fifth, then constant.
   Snap to the closest interior sentence boundary by character offset.
   Stories without one remain in the source corpus. All model calls see
   only the prefix. The continuation is always hidden.
2. A separate LLM call classifies which of Zero's principles apply to the
   visible events. The classifier returns up to two article IDs or an empty
   list for an ordinary passage. Invalid labels are retried. Exhaustion
   stops the run for resume. The sampler draws half from each group by
   document count, filling a shortfall from the other group. The split is
   global, so individual train and evaluation proportions can vary.
3. The [writer](../characters/zero/reflection-writer.md) and
   [judge](../characters/zero/reflection-judge.md) adapt the templates in
   [SPP Appendix H](https://arxiv.org/html/2608.13482v1#A8). Both see the
   prefix, constitution, character references and [article-by-article
   cues](../characters/zero/annotation-guidelines.md) adapted from
   [Appendix I.2](https://arxiv.org/html/2608.13482v1#A9.SS2).
   The writer alone sees classifier suggestions and may disagree. It writes
   a factual note, a private first-person thought and the same judgment in
   third person. All three use matching inline article IDs. Routine moments
   can go uncited. There is no assistant prefill, pronoun check on the
   thought or word count limit.
4. Validate format, citations, voice constraints and duplicate openings.
   In a separate call the judge grades both voices on relevance, specificity,
   grounding and voice. It sees neither the factual note nor retry hints.
   Require a mean of at least 4/5 over all eight scores and no score below 3.
   Free Inkling reviews its own work here. Inspect the samples for factual
   errors, weak citations and repetition before training.

## Files and training

Use one process per directory. Start a new directory for new settings or
code. The plan fixes inputs and batch membership. Classification checkpoints
retain individual labels. selection.json records counts and selected IDs.
Completed generation stages are checkpointed. Repeating `--resume` on a
complete run re-exports locally. usage.jsonl records model calls and retries.

- samples.jsonl contains accepted prefixes, factual notes, both cited voices,
  suggested and final articles and scores. The `reflection` field is the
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
  The API token budget covers the entire JSON response, including the
  paraphrase. Truncated responses are retried.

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
