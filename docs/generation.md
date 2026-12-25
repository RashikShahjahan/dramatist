# Generate Zero's pretraining data

Experiment B adapts [Synthetic Persona Pretraining](https://modelraising.ai/spp/)
to the [reconstructed graph](../characters/zero-rebuild/README.md). The
source documents come from the [GPT-4-only TinyStories V2 training file](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-train.txt).
The official validation file is left untouched. Free Inkling 2 Mini writes
and reviews only Zero's first-person annotations.

For each selected story the generator chooses an interior sentence boundary
with at least 15 words before it and five after it. A fresh Zero simulator
matches only that opening using keywords and MiniLM, then walks the graph.
Inkling gets the opening, character notes and selected cards to write a
15–45 word reflection. A separate review call sees the continuation too,
so it can check whether the thought relies on information revealed later.

Mix both kinds of sequences from the first pretraining step. Reserve
conversations for subsequent supervised fine-tuning with the same Zero
voice. The generator prepares data only.

From the repository root, write a plan in a new directory. Planning makes
no Tinker calls. On first use, it downloads the 2.23 GB training file and
the pinned MiniLM encoder from Hugging Face. The generator verifies the
downloaded stories against the published SHA-256 before sampling.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-v2-pilot --plan-only
```

For offline planning, add `--source /path/to/TinyStoriesV2-GPT4-train.txt`
and `--keywords-only`. Local inputs may be smaller extracts in the same
UTF-8 format, with stories separated by `<|endoftext|>`. The plan records
the actual source checksum. Use `--limit 32` for a small sample.

The default pilot samples 4,150 complete stories without replacement and
selects 415 for annotation. The sampler indexes delimiter offsets on disk,
preserves internal formatting and skips duplicate texts after case and
whitespace normalization, reserved tokens and stories without a usable
boundary. Of every ten sampled stories, eight go to training, one to
validation and one to test. Each annotation stays with its source. Graph
coverage follows the text. There are no quotas per node or edge.

To estimate a 12M training token budget, count the pilot with the student
tokenizer. Multiply the pilot's `--limit` by 12,000,000 divided by its
train `target_tokens` and round up for the new `--limit`. Use a fresh
directory. Same-seed samples overlap, so do not concatenate the two runs.

For generation, install the project's `inkling` extra and set
`TINKER_API_KEY` in the environment. The following command **contacts
Tinker** using only `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
Only selected stories are sent to Inkling along with character notes,
graph cards and candidate reflections. There is no paid fallback.

```sh
python -m experiments.zero.generate_pretraining --output runs/zero-v2-pilot --resume
```

Omitting both mode flags plans and starts a new run. The default batch
holds up to eight items from one split and one document type. Set
`--batch-size` when planning. Adjust `--concurrency` (default four) on
resume if throttled. Use one process per output directory. Each completed
stage saves an atomic batch checkpoint. Resume checks the frozen settings,
code, graph and batch manifest. The manifest contains sampled texts, cuts
and graph walks, so resume needs neither the original file nor the encoder.
Network failures stop the run after bounded retries. Content failures use
a separate budget of four failures per annotation, configurable with
`--attempts`. Exhausted annotations go to `rejected.jsonl`. Their original
stories remain in their splits without the rejected reflections.

## Read the exports

- `train.jsonl`, `validation.jsonl` and `test.jsonl` contain stories with
  source IDs and optional annotations. Annotated rows include graph paths,
  seeds and retry history. Check for invented memories and borrowed details.
  The generator rejects repeated ten-word reflection openings across splits.
  Paraphrases can still cross splits.
- Each `*.streams.jsonl` contains a `document` sequence for every accepted
  passage. After `<doc>`, the model predicts the complete original text and
  `<end>`. Annotated passages also yield a `zero` sequence with `<doc>`, the
  opening up to the stored character offset `cut`, and `<zero>` as context.
  Its target is the reflection and `<end>`. This duplicates some computation
  in exchange for keeping the original continuation independent of the
  reflection without a custom attention mask.
- Tokenize `context` and `target` separately, concatenate them and apply
  next-token loss only to target positions. Normalize over all target tokens.
  Keep attention separate across sequences even when packing. The prefix
  contributes loss once. To make a source-only comparison, keep just the
  `document` rows. The existing dialogue SFT reader expects a different format.
- `usage.jsonl` logs teacher tokens and retries. `summary.json` reports
  counts per split and rejection reasons. Pass `--tokenizer PATH` with a
  local student tokenizer JSON containing atomic `<doc>`, `<zero>` and
  `<end>` tokens to count prediction targets. Repeating `--resume` on a
  completed run re-exports from checkpoints without contacting Tinker.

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
