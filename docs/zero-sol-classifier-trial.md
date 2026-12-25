# Optimizing Sol for Zero’s constitutional classifier

Use [Focus](../characters/zero/classifier-sol-focus.md) with GPT-6.2 Sol
when the priority is reducing Astra's review volume. For the highest
observed recall, keep [V4](../characters/zero/classifier-luna-v4.md)
with Sol. Neither met the 95% recall target on fresh data. The
[generator](generation.md) uses Focus and sends flagged prefixes to Astra.

## Fresh test on 600 passages

Both columns use GPT-6.2 Sol. Scores are population-weighted percentages.
Intervals cover the change from V4 to Focus in percentage points.

| Measure | V4 | Focus | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Flagged for Astra | 31.8 | 27.7 | −4.0 | −6.9 to −1.2 |
| Precision | 51.5 | 57.5 | +6.0 | +0.7 to +11.4 |
| Recall | 89.1 | 86.8 | −2.3 | −9.2 to +4.7 |
| Relevance F1 | 65.3 | 69.2 | +3.9 | −1.2 to +9.2 |
| Exact article F1 | 34.5 | 35.4 | +0.9 | −7.0 to +9.2 |

The precision improvement and lower review volume held up on fresh
passages. The interval for recall permits a material loss. The F1
differences are also uncertain. On a pool of 9,468 passages with the
original sampling mix, these point estimates imply about 383 fewer
Astra reviews and 40 fewer relevant candidates reaching verification.

Before weighting, Astra marked 160 of 600 test passages relevant. Sol
with V4 found 145 and flagged 88 ordinary passages. With Focus it found
140 and flagged 71 ordinary passages. Among relevant cases both caught
133, only V4 caught 12, only Focus caught seven and both missed eight.
All three Astra judgments agreed on relevance in 555 of 600 passages.

The most frequent article among Focus misses was 4.3, with five cases.
For instance, in `v2-1922`, Tom asks a bird why it looks sad. The bird
wants to improve its nest and explains that it is too small to do so.
All three judges picked 4.3. Focus missed it. Its requirement for a
request could exclude cases in which the helper asks first. In contrast,
Focus correctly skipped `v2-9887`, where a dove provides a stick to help
a bird reach its nest. V4 tagged both passages with 4.3.

## Prompt selection

[Focus](../characters/zero/classifier-sol-focus.md) asks Sol to check for
a second, easily missed issue before making a decision. It distinguishes
a request with an unclear purpose or a genuine obstacle from an ordinary
favor. It also asks Sol to notice an unfamiliar term before anyone has
explained it, and to check whether the person who cannot leave wants to.

The first round used 160 development passages. Each row reports weighted
percentages on the same set.

| Prompt | Flagged | Precision | Recall | Relevance F1 | Exact article F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 control | 18.8 | 62.1 | 77.3 | 68.9 | 54.6 |
| Gates, evidence checks by article | 22.4 | 58.3 | 86.8 | 69.8 | 44.0 |
| Examples, paired ordinary and relevant cases | 10.5 | 78.6 | 54.5 | 64.4 | 39.9 |
| Settle, identifying the decisive fact | 18.4 | 62.7 | 76.4 | 68.9 | 46.5 |
| Verify, direct use of the verifier instructions | 11.6 | 75.2 | 58.1 | 65.5 | 48.3 |
| Sweep, a second check for subtle issues | 27.5 | 50.6 | 92.1 | 65.3 | 31.3 |
| Notice, broader coverage of implicit issues | 30.9 | 42.9 | 87.8 | 57.6 | 29.4 |

We advanced Sweep and Notice. Sweep overused article 4.3 on the 600
validation passages. It marked 38 ordinary cases with that article.
A final revision of Sweep, Focus, reduced that count to five. V4 had 16.
The validation estimates below informed prompt selection.

| Prompt | Flagged | Precision | Recall | Relevance F1 | Exact article F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V4 control | 36.8 | 38.1 | 97.5 | 54.8 | 31.2 |
| Sweep | 32.8 | 41.1 | 93.9 | 57.2 | 31.5 |
| Notice | 46.1 | 30.5 | 97.8 | 46.5 | 21.8 |
| Focus | 31.8 | 43.6 | 96.4 | 60.0 | 36.2 |

On validation, V4 and Focus each found 118 of 122 positives before
weighting. Each caught three cases the other missed. Focus sent 30
fewer false positives to review.

## Protocol

Sol screened the same visible TinyStories V2 prefixes as the
[earlier classifier experiment](zero-classifier-trial.md) during tuning. Each worker
received the constitution and its classifier instructions, then only
passage IDs and prefixes. Article numbers were recorded in compact files
of 20 decisions. All model sessions used low reasoning effort.

Each development revision went to a fresh Sol session with the same
160 passages and existing Astra reference labels for scoring. We ranked revisions meeting
90% weighted recall by precision and filled any unclaimed places by
recall. Exact article F1 broke ties. We advanced two revisions.

For validation, we reused the 600 passages from the earlier Sol comparison.
The designers had access to those errors, so this set informed selection.
Each prompt covered three consecutive groups of 200 passages. We required
at least 95% recall, a loss of at most three percentage points from V4,
no decline in exact article F1 and a gain in precision. Focus was the
only revision to meet these validation criteria. We locked its text
before testing it on fresh passages.

We reserved another 600 passages for the final test before evaluating
revisions. We excluded IDs and normalized prefixes from development,
validation and the previous 100-story pipeline pilot. Using seed 160725,
we sampled 450 from the remaining Inkling negatives and 150 from the
remaining Inkling positives, then shuffled them. We used the original
population mix of 8,706 negatives and 762 positives to weight each split.

On the fresh set we used three new GPT-6.2 Sol sessions per prompt,
each labeling 200 stories in the same order. Nine fresh GPT-6.3 Astra
sessions gave three independent judgments per story.
The judges received the constitution, its reading cues and the
[article verifier](../characters/zero/article-verifier.md). They saw no
classifier predictions. A majority determines relevance. Each reference
article needs two votes. Relevant cases without an agreed article count
toward relevance alone. Exact article F1 requires the entire nonempty
set to match, regardless of order.

We used the [existing scorer](../experiments/zero/compare_classifiers.py)
and 3,000 paired bootstrap samples within the two Inkling groups. These
intervals describe sampling uncertainty conditional on the sessions and
reference labels. Decisions within sessions may be correlated. The
judges measure agreement with Astra and have no human calibration.
