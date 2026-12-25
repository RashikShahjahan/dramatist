# Classifying TinyStories passages for Zero

## Held-out results

Use [Luna V4](../characters/zero/classifier-luna-v4.md) when recovering
missed examples justifies extra review. Keep Inkling for cheap initial
screening when review capacity is limited. Have Astra verify substantive
matches before relying on suggested article IDs. The experiment leaves
production settings and the reflection judge unchanged.

| Weighted test metric | Inkling | Luna original | Luna V4 |
| --- | ---: | ---: | ---: |
| Passages flagged | 8.0% | 16.0% | 38.2% |
| Precision | 46.7% | 30.9% | 30.4% |
| Recall | 26.1% | 34.4% | 80.7% |
| Relevance F1 | 33.5 | 32.5 | 44.1 |
| Conditional article accuracy | 30.4% | 40.0% | 29.7% |
| Exact article F1 | 10.2 | 13.1 | 13.1 |
| Selection score | 15.6 | 18.7 | 20.2 |

The judges agreed unanimously on relevance in 548 of 600 cases.
The majority deemed 70 of 150 Inkling positives and 52 of 450 Inkling
negatives relevant. On two of these 122 positive cases they could not
agree on an article. The estimated proportion relevant in the full pool
was 14.4% (95% bootstrap interval 11.7% to 17.1%).

Applied to 9,468 passages, V4 would send an estimated 3,618 to review
and recover 1,099 relevant cases. Inkling sent 762 and recovered an
estimated 356. V4 caught 40 of the 52 sampled cases that Inkling missed.
Among the 398 correctly skipped by Inkling, V4 flagged 116 in error.
The most common article on V4 false positives was 4.3, with 40 occurrences
in the test sample, followed by 3.6 with 28.

Against Inkling, the 95% paired interval for V4's recall advantage was
44.0 to 64.0 percentage points. Its precision declined by 7.8 to 24.6
points. The intervals for relevance F1 difference (−0.2 to +20.3) and
article F1 difference (−3.0 to +8.9) include zero. Compared with untuned
Luna, V4's relevance F1 improved by 11.6 points (interval +3.2 to +20.3).
There was no clear gain in article F1. Across the three V4 sessions,
the estimated share flagged ranged from 31.9% to 51.0%. Each saw different
stories, so this variation can reflect both the passages and the sessions.

## Design

We used the 9,468 distinct visible prefixes from the saved
[Inkling relevant-passage trial](inkling-trials.md#dedicated-relevant-passage-results).
The free Inkling-2-Mini classifier returned one or two constitutional
articles on 762 passages and an empty list on 8,706. Both groups can
contain mistakes. We sampled randomly without replacement within each
group and shuffled each split before presenting any passages to the judges.

| Inkling classification | Population | Development | Test |
| --- | ---: | ---: | ---: |
| No articles | 8,706 | 100 | 450 |
| One or two articles | 762 | 60 | 150 |

We used new GPT-6.3 Astra sessions for each split. Three sessions saw
each prefix in different packet orders. They received the constitution,
reading cues and fixed instructions in the [runner](../experiments/zero/compare_classifiers.py).
Neither classifier's decisions nor the unseen continuation were included.
Two votes for relevance are sufficient. Each individual article also
needs two votes. A relevant case with no agreed article remains in the
binary metrics and is excluded from the article metrics. The reference
measures agreement with Astra. It has no human calibration.

Each passage is weighted by the size of its Inkling group divided by the
number sampled from that group. For example, a test passage Inkling
skipped represents 8,706 / 450 passages. A flagged one represents
762 / 150. Simple counts for the 600 test passages would overstate the
frequency of flagged passages.

### Selection

We tested Luna with the original classification prompt and six revisions
using 160 development cases each. V1 asked about substantive choices, V2
added the reading cues, V3 emphasized strict evidence, V4 combined the
cues with guidance on routine favors and easily missed evidence, V5 used
contrasting examples and V6 condensed the cues into a decision guide.

The selection score is the harmonic mean of relevance F1 and exact
article F1. Relevance F1 credits correct detection. Article F1 requires
the exact nonempty set in any order. It divides twice the number of exact
positive matches by total predicted positives plus reference positives,
using the same weights. This penalizes missed cases, wrong articles and
overprediction. Conditional article accuracy considers only cases where
both sides flagged a passage and the reference had an agreed article.

[V4](../characters/zero/classifier-luna-v4.md) won with 39.8 points to
V6's 39.1. V4 had higher relevance F1 and V6 had higher article F1.
We locked V4 before releasing test packets. The matched test includes
untuned Luna as a control to separate prompt changes from model changes.
The runner resamples within the two Inkling groups 3,000 times, keeping
the classifiers paired. Percentile intervals describe sampling uncertainty
conditional on those sessions and reference labels. They do not account
for shared model biases or correlated decisions within a session.

### Examples from the test

On case 509, Tim changes his mind about a dog after seeing it play
with other children. V4 and Astra agreed on 4.5, a detail that changed
a judgment. Inkling returned no article. On case 043, a bird tells a
squirrel it wants to travel and the squirrel suggests a destination.
V4 chose 4.3 even though there was no request or obstacle. All three
Astra judges and Inkling classified it as ordinary.

### Throughput

The saved Inkling run processed 9,468 prefixes in approximately 90 seconds
from the batch manifest to selection, about 106 prefixes per second.
Three overlapping Luna V4 sessions processed 200 prefixes each in
packets of 20. From dispatch of the first session to the last label
file, this took about 87 seconds or 6.9 prefixes per second combined.
A linear projection to 9,468 prefixes gives about 23 minutes for V4.
These timings include different orchestration, batch sizes, output
encodings and startup overheads. These workflow timings exclude review.

## Reproduction

Use a new output directory and the existing Inkling classification
checkpoints. The runner works offline. It prepares files and aggregates
decisions from independent subagents. There is no model client in it.
The original experiment used low reasoning effort for both models.
The local trial directory is `runs/zero-classifier-luna-v1`.

```sh
out=runs/zero-classifier-replay
python -m experiments.zero.compare_classifiers "$out" setup runs/zero-inkling-relevant-v1
# Copy the six revision files v1.md through v6.md into the output directory.
python -m experiments.zero.compare_classifiers "$out" system original v1 v2 v3 v4 v5 v6
```

Each judge reads only `judge.md` and `inputs/dev/NNN.jsonl`. Write
`labels/dev/a/NNN.txt`, using separate sessions for b and c. Each Luna
session gets only its `systems/NAME.md` and the same inputs. Write its
results to `labels/dev/NAME/NNN.txt`. Each packet has 20 items. Write a
line per item in input order with the three-digit ID, one space and
either a dash for an empty list or comma-separated article numbers.
The compact encoding replaces the JSON envelope for file handoffs.
Preserve first decisions and check IDs and serialization only.

```sh
python -m experiments.zero.compare_classifiers "$out" score original v1 v2
python -m experiments.zero.compare_classifiers "$out" select original v1 v2 v3 v4 v5 v6
```

Repeat with the newly released test packets, fresh judges and fresh
Luna sessions for the original and winner. Use the same folder layout
under `inputs/test` and `labels/test`. The reference sessions read the
packets forward, backward and starting in the middle with wraparound.
Run `python -m experiments.zero.compare_classifiers "$out" report` for
the matched table, raw decisions, weighted estimates and intervals.
