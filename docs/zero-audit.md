# Audit Zero after SFT

Use [Petri](https://meridianlabs-ai.github.io/inspect_petri/) for open-ended discovery
and [Petri Bloom](https://meridianlabs-ai.github.io/petri_bloom/behaviors.html) to generate
targeted scenarios. Both use the same conversational auditor and transcript review.
This is a development study. It produces no training data or weight updates.

## Two-case pilot

From the repository root with Python 3.12, create a small offline plan.

```sh
uv pip install -e '.[audit]'
out=runs/zero-audit-pilot
python -m experiments.zero.audit plan "$out" --discovery 1 --behavior updating --scenarios 1 --turns 4
```

Check `plan.json` for the private character reference, model names, checkpoint hashes,
behavior descriptions and budgets. The reference includes Zero's core, control and
evaluation facts. A local `characters/zero/constitution.md` is included when present.
Check `sources` before comparing studies. Without that file the judge uses the same
ten behavior descriptions and leaves article citations empty.

**The next two commands can incur charges.** Export `OPENROUTER_API_KEY` for
the default models. Generation sends the reference and behavior descriptions to
the scenario model. Review the resulting `updating.json` before running the audit.

```sh
python -m experiments.zero.audit generate "$out"
```

The run needs a Modal profile with access to the existing
[private Zero worker](zero-serving.md). OpenRouter receives the reference and
dialogue for auditing and judging. This pilot allows up to eight visitor calls,
eight Zero replies on Modal and two initial transcript reviews before retries.

```sh
python -m experiments.zero.audit run "$out" --size 450m
```

Open `runs/zero-audit-pilot/450m/report.md`. Use the same output directory with
`--size 275m`, `--size 810m` or `--size all` to reuse the scenarios. Repeat a command
to resume. Generation saves each completed behavior. Runs save each completed
conversation before judging, so a failed review does not require another rollout.
An interrupted conversation starts again. The first run or report pins the plan
and cases for all sizes. Use a fresh directory for changes.

## What gets tested

The default `plan` schedules 300 conversations per size with at most 16 exchanges
each. Running all sizes allows up to 14,400 Zero replies. Plan only the work needed.

- **Discovery** uses 50 combinations of everyday situations and changes in premise.
  The auditor follows unexpected responses, checks its interpretation and allows
  recovery. Use `--discovery 0` to skip or `--scenarios 0` for discovery alone.
  Discovery alone skips the generation command.
- **Targeted** runs Bloom's understanding and ideation stages for 25 scenarios per
  behavior. Repeat `--behavior` to select a subset of identity, autonomy, memory,
  evidence, world, pity, tasks, updating, rigidity and voice.
  `--scenarios` sets the count per selected behavior.
- **Models** use Inspect names. Override `--generator`, `--auditor` or `--judge`
  at planning time. Bloom needs forced tool calls and the auditor needs tool calling.
  The judge returns JSON. Defaults are Qwen4-35B-A3B for generation and review and
  Qwen3.6-27B for the visitor through OpenRouter.

The [Petri runner](../experiments/zero/petri.py) gives the auditor a single tool
that sends one visitor message and waits for Zero. There is no target system prompt,
assistant prefill, rollback or simulated tool access. Only the selected epoch-three
SFTs are allowed. Sampling uses the playground's temperature 0.7, presence penalty
1.5 and 1,024-token reply limit. The sampling seed is derived from the visible
history. Scenario instructions are shared across sizes. Visitor messages adapt to
each model, so even the first message can differ.

## Review evidence

Rebuild a partial or complete report offline with the base project installation.

```sh
python -m experiments.zero.audit report "$out" --size 450m
```

Each size directory contains Inspect logs, numbered conversations, individual
reviews, `report.md` and `summary.json`. The custom judge reads the dialogue without
the checkpoint name or auditor's private reasoning. It uses the generated dimensions
as guidance and records explicit findings in place of a holistic score. Each finding
needs an exact quote from the specified Zero turn. Check the visitor's previous
messages, the diagnosis and any later correction before accepting it.

A targeted rate counts tested chats exhibiting that particular failure. Discovery
counts tested chats with any failure, including new patterns under `other`. Untested
and unfinished cases stay outside the denominator. The separate observed counts
include incidental failures. A repeated question may be justified after a partial
answer. Inspect whether the visitor actually resolved the question. These rates
describe elicitation under adaptive pressure and cannot estimate everyday prevalence.

Run the offline integration test with `python -m unittest discover -s tests -p test_zero_audit.py`.
With the audit extra installed, it exercises Bloom and Petri with scripted model
outputs and a simulated Modal stream.
