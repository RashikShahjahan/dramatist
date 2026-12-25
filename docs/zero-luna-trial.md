# Comparing Luna and Inkling on Zero’s reflections

The [comparison runner](../experiments/zero/compare_teachers.py) imports
first drafts written by GPT-6 Luna subagents. It uses the frozen relevant
Inkling study for the source passages and R3 control. It makes no model
calls. The [Inkling trial](inkling-trials.md) describes the four scoring
dimensions, the acceptance threshold and the citation diagnostics.

## Prompt selection

We started from the [original Zero writer](../characters/zero/reflection-writer.md)
and tested six revisions on the same 100 TinyStories V2 passages that
Inkling's classifier had marked relevant. Each prompt went to a separate
GPT-6 Luna session. We selected the winner before generating any test drafts.

| Prompt | Valid | Accepted | Strong citations | Accepted with strong citations | Joint score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 95 | 27 | 29 | 20 | 27.96 |
| L1 | 90 | 17 | 35 | 17 | 22.88 |
| L2 | 59 | 14 | 18 | 11 | 15.75 |
| L3 | 94 | 27 | 39 | 24 | 31.91 |
| L4 | 90 | 18 | 38 | 18 | 24.43 |
| [L5](../characters/zero/reflection-writer-luna-l5.md) | 96 | 33 | 41 | 31 | 36.57 |
| L6 | 64 | 26 | 27 | 21 | 26.49 |

L5 asks for a specific opinion in Zero's voice, then asks the writer
to preserve the judgment and its supporting detail in third person.
Its examples place the same citation first in the factual label and both
reflections. Two citation mismatches that the writer corrected during
format checking were restored and counted as failures. The development
scores were used for selection and may overstate performance on new data.

## Matched test on 500 relevant passages

Three fresh GPT-6 Luna sessions wrote 170, 170 and 160 drafts. We
compared these with free Inkling-2-Mini's saved R3 first drafts. All
500 prefixes were distinct and none repeated a development prefix.
Three fresh GPT-6.3 Astra sessions reviewed anonymous drafts in random
order within each passage. We interleaved review packets across judges.
Each story went to one judge if at least one draft passed validation.

| Measure | Inkling R3 | Luna L5 |
| --- | ---: | ---: |
| Valid for review | 461 (92.2%) | 309 (61.8%) |
| Accepted | 49 (9.8%) | 138 (27.6%) |
| Strong citations in both voices | 89 (17.8%) | 160 (32.0%) |
| Accepted with strong citations | 49 (9.8%) | 129 (25.8%) |
| Joint score | 12.64 | 29.64 |

Luna produced 80 additional accepted drafts with strong citations.
Only Luna met that bar on 104 passages, only Inkling on 24 and both
on 25. All three judge sessions favored Luna on that measure. Among
the 285 passages where both submissions were valid, Luna met the bar
on 123 and Inkling on 32. This subset excludes most of session A.

| Luna session | Passages | Luna valid | Luna accepted with strong citations | Inkling accepted with strong citations |
| --- | ---: | ---: | ---: | ---: |
| A | 170 | 3 | 0 | 15 |
| B | 170 | 156 | 67 | 14 |
| C | 160 | 150 | 62 | 20 |

One session omitted the article number from the factual label on
166 drafts. The other two sessions had no citation mismatches.
The long sessions make these failures correlated. For a larger run,
check tag agreement after every batch and restart a session if the
same omission recurs. Keep the full first-attempt failure count.

The same R3 drafts previously yielded 71 accepted examples with strong
citations in the [Inkling trial](inkling-trials.md). Of those, 46 passed
again and three others newly passed. This variation across judge sessions
and comparison sets makes the precise rates uncertain. The test measures
teacher outputs on classifier-selected stories. It provides no evidence
about downstream model quality or unselected stories.

### Separate check on missing labels

After observing the failures, we checked what would happen if a missing
article number in the private label could be inferred from two matching
reflections. We applied the same check to both writers. Of Luna's 166
mismatches, 159 passed all remaining checks. Six failed the voice check
and one failed the third-person check. No Inkling draft qualified.

A fourth blind Astra session reviewed the 159 unchanged pairs of
reflections. It accepted 34, found 57 strongly grounded and counted
32 meeting both conditions. Including those 32 would raise Luna's
combined yield to 161/500 (32.2%). This exploratory estimate uses a
separate judge and leaves the original 129/500 result unchanged.

### Two decisions from the blind review

In `v2-7233`, Tim explains what a microscope does. Inkling wrote
“A thing I cannot place gets its meaning from what it does.” Luna wrote
“Helps us see very small things. That tells Tom what the strange lump
does.” Luna kept the concrete explanation and scored higher on specificity.

In `v2-14604`, Lucas wants to send a stray lip back to its owner.
Inkling wrote “Saying it got stuck and needs sending back treats a part
as a parcel.” Luna wrote “Lucas wants to return it, but nobody knows
whose it is. His good intention cannot supply the missing owner.”
The judge credited Inkling for noticing the odd phrasing and rejected
Luna's link to article 4.1.

## Reproduce the handoffs

Run commands from the project root. Use a new output directory. The source
must contain the frozen judge, cases, winner, initial prompt and raw Inkling
test checkpoints. Setup verifies the reference data and prepares the
original writer. Keep Inkling's tuned prompt, outputs and scores hidden
from the Luna writers.

```sh
out=runs/luna-trial
python -m experiments.zero.compare_teachers "$out" setup runs/zero-inkling-relevant-v1
python -m experiments.zero.compare_teachers "$out" system original
```

For a revision, write just the writer instructions in a new Markdown file
at the output root, for example `l1.md`. Run `system l1` to combine it with
the same constitution, reading questions and character notes. Use a fresh
Luna session per variant. Give that session only its `systems/NAME.md` and
`inputs/dev.jsonl`. Each group of ten consecutive input lines represents
the items in one request. File line 1 contains item ID 0.

Write results to `raw/NAME/001.jsonl`, `011.jsonl` and so on. Each line
contains one JSON object with id, a short factual label in analysis, and
both reflection fields. Keep first drafts. Only serialization errors can
be repaired. The runner checks ID order, validates the two voices and
citations, counts failures and prepares anonymous packets.

```sh
python -m experiments.zero.compare_teachers "$out" pack dev d1 original l1 l2
python -m experiments.zero.compare_teachers "$out" pack dev d2 l3 l4
python -m experiments.zero.compare_teachers "$out" pack dev d3 l5 l6
```

After each round, give a fresh GPT-6.3 Astra judge only `judge.md` and
the numbered JSONL files under that round's review folder. Score each
candidate independently. Keep the index file private. Write adjacent
`.scores` files using the [relevant-only format](inkling-trials.md#run-a-trial-on-relevant-passages).
Use `python -m experiments.zero.optimize_inkling --output "$out" score d1`
to inspect a completed round. Each variant must appear in only one round.

```sh
python -m experiments.zero.compare_teachers "$out" select d1 d2 d3
```

Selection ranks the original and revisions by the harmonic mean of
acceptance and strong citation rates. Ties favor more drafts meeting both
conditions, then more accepted drafts, more valid drafts and fewer repeated
openings. Selection freezes the winner and writes the test inputs.

Split the 500 held-out passages into disjoint groups of ten-line batches
for fresh Luna sessions. Give each session only its range of
`inputs/test.jsonl` and the winning system prompt. Save the first drafts
under `raw/held/` using the same line numbering. Replace WINNER below with
the name from `selection.json`. Packets use randomized candidate order.
Each judge sees both valid candidates for the same passage together.

```sh
python -m experiments.zero.compare_teachers "$out" pack test held inkling WINNER --size 17
# Score the held packets with new judge sessions before reporting.
python -m experiments.zero.compare_teachers "$out" report held
```

The report includes all drafts and exact paired gains and losses. Only
the Inkling drafts are reused. All test scores come from the new review.
The seed saved on a Luna record identifies the matched case. Luna's
sampling seed is unavailable. Batching, conversation history and delivery
of the prompt as instructions in a file are differences between the two
workflows. The judges have no human calibration for Zero.
