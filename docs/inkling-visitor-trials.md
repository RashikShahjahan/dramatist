# Optimize Inkling as Zero's visitor

Use the [audit environment](zero-audit.md#codex-scenarios-inkling-visitor-and-codex-review).
Like the [Inkling writer trial](inkling-trials.md), the visitor trial lets Codex
edit prompts between rounds. The runner freezes the inputs, runs matched
conversations, prepares anonymous reviews and ranks the reviewed prompts.
Only `run` needs the local MLX checkpoint and Tinker's free Inkling sampler.
The default audit prompt stays unchanged.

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
