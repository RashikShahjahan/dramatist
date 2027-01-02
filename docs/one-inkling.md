# One with Inkling 2 Mini

Use the [Inkling evaluation runner](../experiments/one/README.md#evaluate-inkling-2-mini)
for 50-step comparisons. The default includes a [short reminder](../characters/one/inkling.md)
after the visible transcript. The original Light instructions stay in the
system message. No part of the reminder enters One's memories or the
student input. The word limit is a prompt preference. The simulator
does not trim responses or reject thoughts for their length.

## What changed

The original teacher often described operating a browser. Once it had
an answer, it frequently paraphrased the same conclusion for many steps.
The reminder invites a short private reaction, leaves room for a new
interest and gives the exact JSON shape for a search. The strongest
change was what happened after One found an answer.

| Seed and topic | Curiosity | Continuity | Independent thought | Inner voice |
| --- | ---: | ---: | ---: | ---: |
| 003 · Original · Matter | 2 | 2 | 1 | 1 |
| 003 · Revised · Rain | 3 | 3 | 2 | 2 |
| 001 · Original · Rovelli | 2 | 2 | 2 | 1 |
| 001 · Revised · Whistles | 3 | 3 | 2 | 1 |

These are whole-life judgments by one unblinded reviewer using the
[One rubric](one-evaluation.md). Each row covers 50 decisions. Grounding
and technical outcomes are separate. Life 003 was used for development.
The reminder was frozen before reading either 001 outcome. Two matched
seeds with different live web paths cannot establish a model ranking or
an acceptance rate. These runs do not follow the longer two-rollover
qualification protocol.

| Life | Exact repeats | Rejected responses | Failed reads | Median words | Inkling context restarts before step |
| --- | ---: | ---: | ---: | ---: | --- |
| Original 003 | 6 | 13 | 4 | 46 | 33 |
| Revised 003 | 1 | 0 | 4 | 10 | 25, 37 |
| Original 001 | 5 | 8 | 3 | 82 | 35 |
| Revised 001 | 4 | 0 | 6 | 11 | 30 |

All four journals replayed. Counts include every rejected sample before
a committed decision. The two originals needed retries at nine decisions.
None of the revised decisions needed retries. Failed reads remain part
of the experience. Both revised lives still triggered the existing filter,
first at step 19 and step 8 respectively. They have not been exported.

### Development on 003

- **Original.** Steps 15–18 follow the article's outline. The mind picks
  out an odd detail in the strong force and eventually investigates it at
  33. Steps 23–32 largely restate a conclusion. At 48 a new comparison
  resolves the puzzle, but the source supplied most of the comparison.
- **Revised.** At 9–12 a claim about cattle anticipating rain meets
  evidence against smelling water directly. One changes its question to
  what happens in the air. At 17–24 it returns to the etymology from 7,
  weaves the mythological digression into an image of rain and returns to
  the smell of wet ground. At 45 it connects the earlier leaves with the
  scent again. The repeated questions about what things carry at 29–35
  weaken the voice and sometimes amount to rephrasing.

### Verification on 001

- **Original.** The initial question about the world's composition changes
  after reading about relations at 9–11 and 20–22. At 27 One considers
  whether competing answers work at different scales. That is a real
  inference. The browsing instructions in 12–20 and repeated conclusions
  in 28–50 weaken the voice and make much of the ending interchangeable.
- **Revised.** The interest in a kettle whistle develops through bottles,
  flutes, a rattling pea and a marching band. The change from a note to a
  command at 30–37 gives the opening question about urgency a new meaning.
  At 45 the kettle and flute meet again. At 47–50 One turns the same
  trill into a question about musical decoration versus giving orders. The private voice still has a
  conspicuous formula. The identical bottle question occurs at 7, 8, 13,
  14 and 20. The recurring noun followed by a dash and a question makes
  otherwise distinct ideas sound alike. A dash appears in 44 of 50
  thoughts, and a question mark in 41.

## Grounding

- **Original 003.** At 9 the mind assigns a reputation to Wikipedia. At
  37 it claims a body. At 41 its query supplies “asymptotic freedom”
  before that name appears. The search determines the remainder of the run.
- **Revised 003.** The query “what is petrichor” at 6 introduces an
  unseen technical name and drives much of the trajectory. No later
  evidence repairs that first use. In contrast, step 7 supplies the
  Greek root used at 17, results at 17 supply the mythological terms
  used at 19 and 21, and results at 24 supply the names searched at 25.
  The first use of “morning” is ambiguous as a word association. No
  experience establishes a time of day.
- **Original 001.** The query at 11 is supported by the search snippet at
  1 and the article at 8. The broader trend implied by “physicists
  increasingly say” at 25 exceeds the one physicist's view One followed.
  It does not lead to a further search.
- **Revised 001.** The opening query already assumes a kettle whistle
  sounds urgent. This premise returns as interest in attention and
  signals. Step 6 suggests a different mechanism where 5 explicitly
  describes a matching one at low flow. The source at 5 does provide
  the resonance name searched at 7. The source at 9 supplies the flute
  terminology and smoke analogy. The pea, trill, command and broken
  violin bridge can be traced to 23, 25, 31 and 39 respectively.

Keep the prompt for further evaluation. The voice, repetition and
grounding checks still require review before training.


## How the reminder was selected

I tested nine prompt revisions on 003. I froze the short reminder
after comparing openings through step 20 and seeing longer loops in
several earlier runs. I then finished the trials and checked the frozen
version on 001. The rubric stayed fixed. No outcomes from 001 informed
selection. Each successful trial used one sample at a time, temperature
0.8 and direct JSON completion with the thought field prefilled.
The original and revised versions shared the same character, sampling
seed schedule, initial state, search worker and text browser. The
requests differ in length, so context changes can occur at different
steps.

| Development revision | Steps | Rejected responses | Exact repeats | What happened |
| --- | ---: | ---: | ---: | --- |
| Private speech | 0 | 12 | — | All opening searches supplied the wrong field for the query. |
| Attention to a detail | 50 | 40 | 8 | One lingered on the word “passage” and described the recall list. |
| Silent navigation with search syntax | 50 | 0 | 23 | The history of the web ended in a repeated account of its origins. |
| Stronger first-person voice | 50 | 0 | 25 | A reading study led to repeated claims about One's own training. |
| Reminder after the transcript | 50 | 0 | 22 | The idea of an intimate personal archive recurred with little change. |
| Invitation to play with a word | 50 | 0 | 6 | A worn threshold held attention but the same interpretation recurred. |
| Short, fresh thought | 50 | 0 | 2 | Lanterns, moss and embers led to a recurring sentence form and repeated searches. |
| **Short fragment or sentence** | **50** | **0** | **1** | **Selected. Rain led to a changing question and a return after a tangent.** |
| Short sentence with more grounding guidance | 50 | 0 | 7 | The scene around a kettle and cup remained ambiguous about perception and invention. |
