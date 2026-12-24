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
