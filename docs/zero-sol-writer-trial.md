# Sol and Luna as writers for Zero

For Sol on constitutionally relevant passages, use
[Precision](../characters/zero/reflection-writer-sol-precision.md).
For ordinary passages, [O6](../characters/zero/reflection-writer-luna-o6.md)
won development on acceptance. [Cadence](../characters/zero/reflection-writer-sol-cadence.md)
produced more varied openings. The [generator](generation.md) uses
Precision and Cadence with Sol, with Astra verifying article suggestions
and reviewing draft pairs.

## Held-out first drafts

Every row covers the same 60 relevant and 60 ordinary TinyStories V2
prefixes. Each pair of reflections is one attempt. The last two rows
reuse the same Precision outputs. The development winners use the same
O6 outputs as the Sol control.

| Writer and prompts | Valid | Relevant accepted | Ordinary accepted | Total accepted | Repeated openings among accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Luna · L5 and O6 | 114 | 25 | 32 | 57/120 (47.5%) | 3/57 |
| GPT-6.2 Sol · L5 and O6 | 114 | 56 | 50 | 106/120 (88.3%) | 71/106 |
| GPT-6.2 Sol · Precision and O6 | 115 | 59 | 50 | 109/120 (90.8%) | 29/109 |
| GPT-6.2 Sol · Precision and Cadence | 111 | 59 | 48 | 107/120 (89.2%) | 8/107 |

Switching writers with [L5](../characters/zero/reflection-writer-luna-l5.md)
and O6 fixed added 49 acceptances. Switching Sol to the development
winners added three more. In the paired comparison, 54 passages passed
only with the Sol development winners, two only with Luna, 55 with both
and nine with neither.

### Article-relevant passages

Precision gave Sol 54 accepted reflections with strong citations, versus
49 for Sol with L5 and 25 for Luna with L5. All three judges saw 20
passages apiece. Each accepted more of the Precision drafts than Luna’s
drafts, with respective counts of 20 vs 7, 20 vs 9 and 19 vs 9. On
Precision against Sol with L5, four passed only with Precision and
one passed only with L5.

In `v2-6941`, Tim can blow air but cannot whistle. His sister Lily offers
to teach him. Luna wrote “Tim tried and got no sound. Lily offered to
teach him, so she has found where he is stuck.” Sol with Precision wrote
“Tim's already getting air out. What does Lily do with her lips to get
a note?” The question pinpoints the missing step.

Precision also changed the rhythm. With L5, 52 of Sol’s 56 accepted
thoughts began with “I'd”, “I like” or “I reckon”. With Precision,
none did. Fourteen of 59 still used a first-person pronoun somewhere.
This is a strong shift in style, and it could go too far for a corpus
that needs a mix of openings.

### Ordinary passages

Cadence passed on three passages where Sol with O6 failed, and failed
on five where O6 passed. It had nine citation mismatches, compared with
five for O6. Seven of Cadence’s nine mismatches occurred in the same
30-passage writer session. Among accepted ordinary drafts, 20 of 50
with O6 started with “I like”. Cadence reduced repeated two-word
openings from 29/50 to 5/48, although 16 of 48 still began with “A”.
We count every appearance after the first of the same two opening
words, ignoring capitalization and punctuation apart from apostrophes.
This measures a surface habit and says little about variety of ideas.

In `v2-12704`, Joey brings home a cauliflower he found in the grass.
Sol with O6 wrote “I like how little it takes to please Joey's mum.
A cauliflower out of the grass does it.” With Cadence it wrote
“That cauliflower in the grass got a better welcome than I'd give it.”
Both passed.

## Development

We used the [classifier trial](zero-classifier-trial.md) to find passages
with existing independent article votes. Relevant passages had a Luna V4
flag and an article supported by at least two of three GPT-6.3 Astra
sessions. Ordinary passages had a majority vote against relevance. The
production pipeline uses a single verifier and skips unflagged passages.
Astra received no proposed articles during the writer review.

We sampled without replacement within the classifier study’s development
and test splits. We excluded the ten pilot stories, prefixes from both
Luna writer development sets and duplicate normalized prefixes. This
holds out data for the current prompt comparison. Some stories may have
appeared in earlier trials. The balanced sample gives no estimate of
article prevalence or downstream effects on the student.

We tested three revisions against the original Luna prompts in fresh
GPT-6.2 Sol sessions. Precision asks what single fact changes the
judgment and checks the relation against the article. Voice uses worked
examples of dry, personal reactions. Detail asks what would change
Zero’s opinion if the facts were different. On ordinary stories it
asks about a small pleasure or inconvenience.

| Prompt | Relevant valid | Accepted | Accepted with strong citations | Joint | Ordinary valid | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L5 and O6 | 23 | 23 | 23 | 95.83 | 24 | 22 |
| Precision | 24 | 23 | 23 | 95.83 | 24 | 14 |
| Voice | 23 | 22 | 21 | 89.53 | 24 | 20 |
| Detail | 24 | 19 | 18 | 81.20 | 23 | 20 |

Each cell counts first drafts out of 24, except the joint score. We
ranked relevant prompts by the harmonic mean of acceptance and strong
citation percentages, then by counts passing both, accepted and valid.
A strong citation requires explicit tagging and grounding of at least
4/5 in each voice. Precision won on validity. Ordinary prompts ranked
by acceptance then validity. Remaining ties favored fewer repeated
two-word starts among valid drafts, then higher mean score.

In a second ordinary round, we added Cadence, a narrower edit to O6
targeting repeated openings and speculative questions. Fresh judges
rescored O6 and Voice alongside it. O6 passed 23 of 24. Voice and
Cadence each passed 20. Cadence repeated one opening, Voice two and
O6 fourteen. We kept O6 as the development winner and also locked
Cadence as the strongest new ordinary candidate for a diversity check.

## Review procedure

We used low reasoning effort throughout. For each test condition and
category, two fresh writer sessions handled 30 passages each, in groups
of ten. All writers saw the same prefix, article suggestions and
character references. We validated first attempts with
[the existing checks](../experiments/zero/pretraining.py) and counted
invalid drafts as failures. One Sol O6 writer edited two items during
format checking. We recovered the original lines before review, including
one citation mismatch. No retries entered the comparison.

For each category, three fresh GPT-6.3 Astra sessions received interleaved
sets of 20 test stories. Each judge saw all distinct valid pairs for
a given story in shuffled order, without writer identities, suggestions,
factual labels or previous scores. Judges used the
[existing rubric](../characters/zero/reflection-judge.md) with compact
score lines. An accepted pair needs a mean of at least 4/5 across eight
scores and no score under 3. Only the first-person text with citations
removed would be used as a training target.

The results describe these sessions. Writer habits within each batch
are correlated and the judges have no human calibration. Small changes
in the number accepted can reflect those effects.
