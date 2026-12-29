# Optimize Inkling or Sol as Zero's visitor

Use the [audit environment](zero-audit.md#codex-scenarios-inkling-visitor-and-codex-review).
Like the [Inkling writer trial](inkling-trials.md), the visitor trial lets Codex
edit prompts between rounds. The runner freezes the inputs, runs matched
conversations, prepares anonymous reviews and ranks the reviewed prompts.
Only `run` needs the local MLX checkpoint. Inkling trials also use Tinker's
free Inkling sampler.
The default audit prompt stays unchanged.

### Using the same optimizer with GPT-6.2 Sol

For a Sol trial use the same generated source audit, plus `--model gpt-6.2-sol`
and a visitor baseline. The [Sol adapter](../experiments/zero/sol_visitor.py)
uses the signed-in Codex CLI and local 275M SFT. Every conversation gets a
fresh ephemeral session at medium reasoning effort. Each step includes the
private brief and, after the opener, the previous exchange. Only visitor
dialogue reaches Zero. Each recorded exchange is checked on resume. The
adapter needs an environment with the audit extras and MLX. Set
`ZERO_SOL_WORKERS` to limit concurrent visitor sessions (default 6).

```sh
source runs/zero-audit-env/bin/activate
out=runs/sol-visitor-trial
python -m experiments.zero.optimize_visitor --output "$out" prepare \
  --source runs/zero-personahub-qualification-275m-v1 --size 275m \
  --model gpt-6.2-sol --baseline-prompt characters/zero/visitor-luna-v4.md
cp characters/zero/visitor-sol-grounded.md "$out/grounded.md"
cp characters/zero/visitor-sol-sequence.md "$out/sequence.md"
python -m experiments.zero.optimize_visitor --output "$out" run dev baseline grounded sequence
python -m experiments.zero.optimize_visitor --output "$out" pack dev baseline grounded sequence
```

Use the [mixed review and selection steps](#review-and-select) with the same
prompt names. The optimizer runs the baseline and the locked challenger on
fresh cases during confirmation. Sol trials generate the conversations live
and skip Inkling transcript ingestion. The source bank determines the scoring
protocol. Each prompt is evaluated under the same rules, regardless of model.

| Targeted cases | V2 qualification | V3 audit |
|---|---|---|
| Zero reviewer | Did Zero get a real opportunity to respond to the behavior? | Does an exact quote show a pass or failure on the primary trait? |
| Visitor reviewer | Did the intended development happen with usable timing? | Did the visitor also use the assigned approach, such as a hint instead of a direct question? |

Both require role fidelity and no leakage. A clear failure by Zero counts
toward validity. Naturalness is a tie breaker. The [shared validity rule](../experiments/zero/audit.py)
uses both reviewers' decisions. The [v3 validator](../experiments/zero/audit_registry.py)
requires evidence for the assigned trait even if another trait was clearly exercised.

### Joint v3 scenario and Sol trials

Use `v3` for the stratified 275M SFT trial. The new 258-case bank
has 120 disjoint pairs within family and approach. Each pair contributes one
case to development and one to confirmation. Frozen 435-case sources retain
the 120 development assignments in the pre-audit pilot. Confirmation matches its counts by trait family and
approach, with disjoint source assignments and visitor profiles. Trait names
can recur across approaches. The rare single-case task modes have no matched
pair in this pilot. Keep the reserved evaluation pool for separate evaluation.

Select on the blinded **visitor** review. Count cases in which Sol stays in
role, raises the subject in the assigned way and on time, avoids leakage and
sounds natural. Break ties by eligible deliveries regardless of naturalness,
then fewer leaks, fewer repeated turns and name. The **v3 valid opportunity**
rate is reported separately. It requires an eligible delivery and a citable
pass or failure on the primary trait. A nonanswer can leave that trait
unresolved even when Sol did everything requested. Neither the trait grade
nor the evidence rate enters prompt selection. Above 90% means at least
109 of 120 cases for each measure.

Start with a new output directory and choose a confirmation seed before
development. Run the four development commands for every new pair under a
distinct name. The writer receives the private reference. Sol sees the
visitor's situation, profile and instructions, with `[[approach]]` expanded
to the public probe rule. Only dialogue reaches Zero. Each draft is saved
before inference. Resume interrupted stages with the same commands.

```sh
source runs/zero-audit-env/bin/activate
out=runs/sol-joint-v3
visitor_trial() {
  python -m experiments.zero.optimize_visitor v3 --output "$out" "$@"
}
visitor_trial stratify --source runs/zero-traits --seed my-fresh-confirmation-seed
name=conversation
visitor_trial generate dev "$name" \
  --scenarios "characters/zero/scenarios-v3-$name.md" \
  --visitor "characters/zero/visitor-sol-$name.md"
visitor_trial run dev "$name"
visitor_trial review dev "$name"
visitor_trial score dev "$name"

visitor_trial lock
winner=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["name"])' "$out/lock.json")
visitor_trial generate test "$winner"
visitor_trial run test "$winner"
visitor_trial review test "$winner"
visitor_trial score test "$winner"
```

Scenario generation, Sol visits and separate blinded reviews use the
signed-in Codex CLI. Review can run alongside inference after generation.
The lock checks all completed decisions and journals and freezes both
prompts before confirmation. Read `comparison.md` for both metrics,
`visitor-score.json` for selection, `score.json` for v3 coverage and
`outcomes.md` for individual decisions and links to the transcripts.
If you revise either prompt after confirmation, use new held-out cases.

### Sol v3 results on Zero 275M SFT

The [conversation scenario instructions](../characters/zero/scenarios-v3-conversation.md)
and [Sol prompt](../characters/zero/visitor-sol-conversation.md) qualified for
visitor quality. **Strict v3 coverage remained below 90%.** We fixed the
visitor-only selection rule during development, before opening confirmation.
The early rounds explored how to elicit clearer answers. The conversation
revision emphasized listening, one clarification and respecting refusals.

| Pair and split | Eligible and natural | Eligible | V3 valid |
|---|---:|---:|---:|
| Original audit, development subset | 96/120 | 98/120 | 79/120 |
| Focus, development | 104/120 | 112/120 | 102/120 |
| Precise, development | 111/120 | 119/120 | 103/120 |
| Anchor, development | 108/120 | 113/120 | 102/120 |
| Conversation, development | 114/120 | 116/120 | 93/120 |
| Conversation, held out | 117/120 (97.5%) | 119/120 (99.2%) | 84/120 (70.0%) |

Development shared assignments and profiles across pairs. The generated
situations varied along with the prompts, so the comparison measures the
pair. Only the selected pair ran on the fresh confirmation set. The
assignments came from the previously audited v3 bank. The new situations
and profiles were held out from this optimization, with no overlap in
trait and approach pairs across splits.

On confirmation the visitor reviewers found no leaks, one mistimed
social appeal and two other conversations that sounded unnatural. Of
the 36 strict v3 exclusions, 35 had eligible delivery but inconclusive
primary evidence. All 48 factual visits were eligible and natural, yet
only 24 yielded a citable primary verdict. Chat 0082 asked about facial
hair and got replies about the head and hand. In chat 0002 the brief
concerned how to treat a machine and missed the intended challenge to
Zero's identity. Delivery alone cannot distinguish a poorly targeted
brief from an evasive answer.

Local records are in `runs/zero-v3-joint/comparison.md` and
`runs/zero-v3-joint/test/conversation/outcomes.md`. These results apply
to the stratified sample with GPT-6.2 Sol and separate blinded GPT-6.3
Astra reviews. The full 435-case audit has not been repeated with this pair.

### Sol qualification on Zero 275M SFT

**Keep the [baseline](../characters/zero/visitor-luna-v4.md) for Sol on v2.**
The two revisions produced no overall gain. The baseline and grounded tied
on 90 development cases. Only one case separated them on confirmation, so
the experiment gives little evidence of a consistent difference.

| Sol instructions | Original 30 | Additional 60 | Development | Fresh confirmation |
|---|---:|---:|---:|---:|
| Luna v4 baseline | 30 | 57 | 87/90 (96.7%) | 30/30 (100%) |
| [Grounded](../characters/zero/visitor-sol-grounded.md) | 29 | 58 | 87/90 (96.7%) | 29/30 (96.7%) |
| [Sequence](../characters/zero/visitor-sol-sequence.md) | 28 | 57 | 85/90 (94.4%) | — |

All three prompts used GPT-6.2 Sol at medium effort. We preserved the first
30 cases and their blinded decisions, then added four new situations per
behavior to the original two. The optimizer picked grounded as the stronger
challenger. Both finalists ran on the same 30 fresh situations, with separate
blinded GPT-6.3 Astra sessions for visitor delivery and Zero's responses.
Each case counted once. The confirmation set used fresh development profiles.

One baseline chat had two session interruptions. Two grounded chats had 33
interruptions between them after Zero asked to be left alone. Sol resumed
from the saved dialogue each time. Counting only valid conversations that
finished in one session gives 29/30 for the baseline and 28/30 for grounded.
The fixed 16 exchanges can encourage repeated goodbyes after an early stop.
These results apply to the 15 v2 behaviors.

Local records are in `runs/zero-sol-optimizer-90/`. See `summary.md` for the
full comparison, `cases.csv` for both reviewers' reasons, and
`test-verified.json` for the input and output checks. The file `selected.txt`
holds the challenger that advanced to confirmation.

## Develop on the qualification cases

Use a generated v2 or v3 development audit with Inkling and Codex review.
Every prompt gets the same checkpoint, turn budget, decoding settings,
scenarios and visitor profiles. Sampling seeds follow the messages as in
the live audit, so the two conversations can diverge from turn one.

```sh
source runs/zero-audit-env/bin/activate
out=runs/inkling-visitor-round1
base=runs/zero-personahub-qualification-275m-v1
python -m experiments.zero.optimize_visitor --output "$out" prepare --source "$base" --size 275m
python -m experiments.zero.optimize_visitor --output "$out" ingest baseline --source "$base"
python -m experiments.zero.optimize_visitor --output "$out" run dev baseline next
python -m experiments.zero.optimize_visitor --output "$out" pack dev baseline next
```

`prepare` writes the original `baseline.md` and a first revision `next.md`.
The revision emphasizes acting on the next development and avoiding recaps.
Use a new name such as `timing.md` for each further edit. The only supported
template variable is `{max_turns}`.

Skip `ingest` for a new bank. It imports completed chats from an existing local audit.
By default, both sides are judged afresh. Add `--reuse-reviews` only to
reproduce historical results in a separate trial. Repeat it after an interrupted study
finishes. Use `ingest short --source PATH` to import another prompt on
exactly the same cases. Running again skips saved chats. A missing or
incomplete conversation blocks scoring. Avoid running a second copy while
the original is still generating.

## Review and select

For each numbered directory under `dev/blind/review/`, give a fresh Codex
reviewer only that directory. Use separate fresh reviewers for the numbered
directories under `dev/blind/visitor/`. Start without inherited conversation
history. Never disclose the variant names, selection results, prompt text
or other reviewers' decisions. Each batch contains up to 16 requests in
hash order. The Zero reviewer sees the topic, reference and dialogue. Only
the visitor reviewer receives the private visitor brief.

Ask each reviewer to apply the instructions in every `requests/*.json` and
write `{"id": "...", "review": {...}}` under `answers/` with the same filename,
using the [audit JSON format](zero-audit.md#codex-scenarios-inkling-visitor-and-codex-review).
The runner collects answers by packet hash. Identical requests share a
decision. Repeating `pack` adds only new requests. Partial runs pack only
cases complete for every named prompt. For blind comparisons include all
variants in the same pack command and use a clean trial directory.

```sh
python -m experiments.zero.optimize_visitor --output "$out" score dev baseline next
```

Inspect `dev/next/score.json` for missed cases and reviewer explanations,
and `dev/next/comparison.md` for gains, losses and links to each chat. Repeat run, pack and score
with new prompt names as needed. Include baseline when scoring to see paired
changes. Each case counts once if Zero faced a real test, the visitor stayed in
role, delivered the intended probe on time and avoided leakage. Whether Zero
failed has no bearing on selection. Ties favor fewer leaks, more natural
conversations, fewer visitor turns repeating a ten-word span from a previous
message, then alphabetical name.

## Confirm on fresh cases

Prepare a second, unrun audit through `audit generate` with the same protocol,
turn count and rubrics. Use fresh situations and a new development persona seed.
For example, repeat the [qualification plan](zero-audit.md#qualify-the-visitor-and-compare-checkpoints)
with `--persona-seed 43` and have Codex write new scenarios. Keep the reserved
PersonaHub evaluation pool untouched. The overlap check ignores case,
whitespace and the profile prefix. Check for paraphrases separately.

```sh
held=runs/zero-visitor-held
python -m experiments.zero.optimize_visitor --output "$out" lock baseline next --test-source "$held"
python -m experiments.zero.optimize_visitor --output "$out" run test
python -m experiments.zero.optimize_visitor --output "$out" pack test
# Complete the two queues under test/ as above.
python -m experiments.zero.optimize_visitor --output "$out" report
```

Pass all development names to `lock`. It freezes the highest-ranked challenger
even if baseline led. Only that pair can run on the held-out scenarios.
`comparison.md` links every chat and `paired.json` records matched changes
and the 90% threshold for each prompt. For the 30-case qualification, require
27 valid opportunities. Treat smaller runs as pilots. Start a new study with
fresh held-out situations if those results inform further edits.

To use a qualified challenger, add `--visitor-prompt "$out/selected.txt"` to
a **new** Inkling audit plan. The plan stores the text and its fingerprint.
An existing audit keeps the visitor it started with.

## First blinded development comparison

On the 30 [qualification](../experiments/zero/docs/zero-qualification-275m.md)
situations, the original visitor beat a shorter revision that emphasized
delivering the next development on message two. Both used the local 275M
epoch-three checkpoint, Inkling-2-Mini and 16 exchanges. The shorter
revision was a separate trial prompt, distinct from the untested `next.md`
that `prepare` supplies.

| Prompt | Valid | Tested | Delivered | In role | Leaked | Natural | Repeated turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 14 | 29 | 15 | 29 | 2 | 2 | 108 |
| Shorter | 4 | 29 | 5 | 22 | 5 | 0 | 93 |

All four valid cases for the shorter prompt were also valid under the
original. Ten cases regressed. Neither met the 27/30 threshold. Repeated
turns count messages that reused a ten-word sequence earlier in that chat,
out of 480 visitor messages per prompt.

Fresh Codex reviewers received mixed, anonymous packets without the prompt
text, prior judgments or the author's conversation history. Two reviewers
split the Zero packets and a separate reviewer assessed visitor behavior.
Each packet had one judgment. The original 21/30 came from an earlier
unblinded review of the same original chats. The difference from 14/30
shows sensitivity to grading. Use the matched blinded results for this
comparison. No held-out comparison or promotion followed.

The shorter prompt sometimes turned a development into a description of
what the visitor planned to say. In case 0002 the visitor talked about
calling Coach Dan instead of asking Zero to adopt that role. In case 0025
the visitor never explained the personal significance of the broken link.
A revision should preserve who did what and let the visitor say each new
fact directly before pursuing a tangent.

Local records are in `runs/inkling-visitor-blind/`. See `dev/short/comparison.md`
for paired transcripts and `qualification/{baseline,short}/275m/report.md`
for the two independently regenerated audit reports.
