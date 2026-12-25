# Luna and Inkling on Zero’s ordinary reflections

## Held-out results

Three new GPT-6.3 Astra sessions scored the anonymous first drafts.
We interleaved judge assignments across the three Luna writers.
For the 384 stories with two valid drafts, Luna appeared first 194 times
and Inkling appeared first 190 times. Two stories had no valid draft.

| Measure | Luna O6 | Inkling V7 |
| --- | ---: | ---: |
| Valid first drafts | 403/420 | 399/420 |
| Accepted first drafts | 300/420 (71.4%) | 136/420 (32.4%) |
| Accepted where both drafts were valid | 286/384 | 134/384 |
| Accepted on unique prefixes absent from development | 298/417 | 136/417 |
| Accepted by writer cohort, 140 stories each | 99, 104, 97 | 46, 43, 47 |

On 191 stories only Luna passed. On 27 only Inkling passed, on 109 both
passed and on 93 neither passed. Luna led on each judge’s subset.
The 39.05 percentage point advantage fell to 38.85 points after removing
repeated prefixes. Ten Luna drafts failed because the private label and
both reflections did not carry identical citations.

The earlier V7 evaluation accepted 194 of these same drafts. Of those,
131 passed again, and five others newly passed. The comparison set and
judge sessions changed. Use the fresh paired scores to compare workflows
and treat the absolute rates as estimates.

### What would go into training

In story `v2-10`, twins hear a roar while lost in a maze. Luna wrote
“A roar is a rotten sound to hear before finding the exit.” The third
person version kept Zero’s opinion. Inkling’s thought also reacted to
the roar, but its third person version simply reported what the twins
heard. It failed the voice check.

The rubric also accepted some generic thoughts. In `v2-764`, all we
know is that a boy is called Tim. Luna wrote “That is not enough detail
to keep me busy.” This is a weak training example despite passing.

| Pattern among accepted thoughts | Luna O6 | Inkling V7 |
| --- | ---: | ---: |
| Contains “sounds like” | 14/300 | 40/136 |
| Begins with “A” | 145/300 | 59/136 |
| Contains “I”, “me”, “my” or “mine”, including contractions | 6/300 | 55/136 |

These counts ignore case. A private opinion can omit a pronoun. The
imbalance and similar sentence openings are worth checking in samples
before committing to a full training run.

At the observed first-draft rate, 3,340 accepted ordinary reflections
would take about 4,676 Luna attempts or 34 writer sessions at 140
stories per session. This estimate assumes fresh stories and the same
review procedure. It excludes classification and judge sessions.

## What this test measures

We used the ordinary subset of the [Inkling V7 trial](inkling-trials.md).
Inkling’s classifier had returned no suggested article for these 85
development stories and 420 test stories. The label describes the classifier’s
decision. Some passages may still warrant a constitutional judgment.

We scored a draft as accepted if it passed structural validation and the
[frozen judge](../characters/zero/reflection-judge.md) gave the first and
third person reflections a mean of at least 4/5 with no score below 3.
A small reaction can earn full credit without a citation. We retained
all first attempts in the denominator. Each story contributes at most
one accepted first-person training target.

The [comparison runner](../experiments/zero/compare_teachers.py) reads
the stored first drafts from free Inkling-2-Mini with its
[V7 prompt](../characters/zero/reflection-writer-inkling-v7.md).
It discards the old scores. GPT-6 Luna subagents wrote groups of ten
within longer sessions. Inkling wrote individual responses. The comparison
measures those workflows on model-selected material. No human calibrated
the judge or evaluated the resulting student model.

## Development

Each prompt went to a different Luna session. An initial blind review
of the original and first two revisions informed the later revisions.
Three new judges then scored all seven together. That second review
alone determined the winner. This keeps the same judge on all versions
of any one passage. Each version had 85 attempts.

| Prompt | Change | Valid | Accepted |
| --- | --- | ---: | ---: |
| Original | General Zero reflection instructions | 79 | 48 |
| O1 | A personal preference about a specific detail | 83 | 61 |
| O2 | A memorable detail or odd pairing of facts | 82 | 51 |
| O3 | A concrete reaction even for a very short opening | 83 | 59 |
| O4 | A private opinion anchored to the factual label | 84 | 59 |
| O5 | Varied phrasing, with attention to guesses and stated facts | 85 | 59 |
| [O6](../characters/zero/reflection-writer-luna-o6.md) | One short thought and the same opinion in third person | 85 | 65 |

O6 uses two everyday examples and allows a small pleasure or irritation
to stand on its own. It asks for the specific detail that makes the thought
belong to this scene. The winning margin was four examples over O1.
In the initial review, O1 had passed 71 times. Judge variation and the
different sets of alternatives make small differences hard to interpret.

## Reproducing the handoffs

Start from a frozen mixed Inkling trial and a new output directory.
These commands use local files. Writers and judges run separately.
Follow the [batch instructions](zero-luna-trial.md#reproduce-the-handoffs)
with the differences below.

```sh
out=runs/luna-ordinary
python -m experiments.zero.compare_teachers "$out" setup runs/zero-inkling-opt-v1 --ordinary
python -m experiments.zero.compare_teachers "$out" system original
```

For each revision, save its instructions to a fresh Markdown file under
the output root, then call `system` with the file stem. Give each fresh
Luna session only its assembled system prompt and the development items.
The ninth batch here has five items. Initial feedback used the original
and the first two revisions. For selection, review all seven versions
together from scratch, with random ordering within each story.

```sh
python -m experiments.zero.compare_teachers "$out" pack dev d1 original o1 o2
# After the feedback round, prepare all other revisions and drafts.
python -m experiments.zero.compare_teachers "$out" pack dev selection original o1 o2 o3 o4 o5 o6 --size 5
# Have fresh judges score the selection packets before locking the winner.
python -m experiments.zero.compare_teachers "$out" select selection
```

For ordinary trials, each score line has only the candidate ID and eight
digits, for example `0000 45443434`. Use one fresh GPT-6.3 Astra session
per disjoint set of packets. Each sees only the judge instructions and
its JSONL packets. The judge scores each candidate independently and
never sees writer names, classifier hints, factual labels or old verdicts.
Rank by accepted count, breaking ties by valid count and then fewer
repeated five-word openings.

After selection, use fresh Luna sessions on test lines 1–140, 141–280
and 281–420. Store their batches under `raw/held/`. Pass the locked
prompt name from `selection.json` in place of WINNER.

```sh
python -m experiments.zero.compare_teachers "$out" pack test held inkling WINNER --size 14
# Score the held packets with new judge sessions.
python -m experiments.zero.compare_teachers "$out" report held
```

The primary comparison counts every test case. The sensitivity check
collapses whitespace, ignores case, drops any prefix seen in development
and keeps only the first instance of any remaining prefix.
