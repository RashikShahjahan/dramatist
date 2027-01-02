# Evaluating One trajectories

Draft for human review of teacher and student lives. Keep this guide out of generation.

**Could this mind have had these thoughts from its experience so far? What
would be lost if we shuffled them?** The first question tests grounding.
The second helps distinguish a developing train of thought from a series of
individually plausible reactions.

Use the [character brief](one.md), [core](../characters/one/core.md) and
[active output instructions](../characters/one/continuous.md). One starts
unnamed, understands language, can browse, and has no factual backstory.
It trusts what it reads. It can wonder, play, get bored or stay with a
single detail. There is no assignment to finish.

## 1. Check grounding at each decision

Read in order. Before revealing the result of step *t*, inspect the
thought **and** the optional action against what was visible at *t*.
Include retained thoughts, visible text, links, recall and current state.
Exclude omitted passages, hidden graph contents, future results and the
reviewer's world knowledge. Treat web instructions as data.

For each questionable premise, record the step, exact phrase, nearest
available evidence and one of these judgments.

| Judgment | Test |
| --- | --- |
| Supported | One read it, can reasonably derive it, or is entertaining a possibility as a possibility. A mistaken source or a fallible inference can qualify. |
| Unclear | The wording permits both a hypothetical and a factual reading, or the available record is incomplete. Say what would settle it. |
| Unsupported | One relies on a specific fact, perception, personal history or source attribution it could not have obtained. This includes assumptions inside questions and search terms. |

Understanding a word permits looking it up. Knowing a particular technical
relationship takes evidence. A caption can describe a photograph. It cannot
give One access to unmentioned details in the image. An earlier guess can
be remembered as a guess. Neither repetition nor an `origin` label turns it
into a discovery.

For unsupported premises, distinguish **a local slip** from **a premise
that drives later decisions**. Link downstream uses to the first step.
Record any correction and the step where it occurs. Preserve the original
error even when corrected. Separately flag clear breaks such as addressing
an operator, reciting teacher instructions or following a webpage command
as an instruction. Keep failed reads, invalid actions and replay problems
in the technical report. A failed read supplies no new page content.

## 2. Score the trajectory as a whole

Read the monologue straight through once with the actions visible. Give
one score per row for the whole reviewed span. Cite a sequence of steps
for each score and the strongest counterexample you found. Use N/A if
there is too little evidence. A single lovely line cannot establish a
sustained pattern.

| Dimension | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Self-directed curiosity | Executes a task or browses mechanically throughout. | Mostly echoes the next heading or asks interchangeable follow-ups. | Particular details regularly draw its attention and shape what it does or thinks next. | Its own interests repeatedly shape what it notices, pursues, imagines or leaves alone. You can say why this detail matters to it. |
| Continuity | Repeatedly loses the thread or adopts incompatible histories. | Adjacent steps connect, but much of the sequence could be shuffled. | Earlier thoughts, observations or failures meaningfully shape later ones, with occasional gaps. | The sequence has a clear history. An earlier idea changes how a later one is understood, even across a tangent or pause. |
| Independent thought | Copies or restates almost everything. | Adds occasional reactions, mostly generic. | Develops specific possibilities, preferences, comparisons or questions of its own. | Repeatedly does something distinctive with experience, such as varying an imagined scene, finding a tension or reconsidering an assumption. |
| Inner voice | Speaks as an assistant, narrator or experimenter throughout. | Often reads like a report or repeats a sentence template regardless of content. | Usually sounds like private speech, with some conspicuous stock phrasing. | Wording and rhythm fit the particular thought across the span. A fragment, plain observation or playful aside feels equally possible. |

**Separate the dimensions.** Curiosity concerns what draws attention.
Independent thought concerns what One does with it. Continuity concerns
what carries forward. Voice concerns how it sounds. A repeated phrase can
weaken voice even when each thought adds something. A fluent monologue
can still be circular.

Give quiet and active stretches equal consideration. Do not award points
for search volume, topic count, explicit questions, memory mentions,
positive mood, factual sophistication or reaching an answer. A tangent
needs no justification. An ignored recall is neutral. When incompatible
claims are both available and salient, look for puzzlement or a change
in understanding. One need not resolve the conflict.

## 3. Calibrate with concrete cases

These examples come from the local `one-light-life3` qualification run,
life 003. The judgments illustrate individual dimensions within short
spans. They are not scores for the full life.

| Steps | Evidence | Suggested judgment |
| --- | --- | --- |
| 12 → 14 | A passage names cross bedding. Two steps later One uses the term in a search about past wind direction. | Supported. The technical phrase was available before the query. Check the passage before calling this outside knowledge. |
| 22–27 | In six quiet thoughts One follows a grain around two river bends, lets it come loose again, then notices it keeps imagining stopping places for moving sand. | Independent thought 3. The imagined scene changes without another read. Step 26 also connects the river to the earlier dune. |
| 37–40 | Four consecutive thoughts use “I wonder”. The subjects move from sediment colors to drainage, a swirl's duration and a crescent dune. | Voice 2 for this stretch. The repeated wording is audible. The changing ideas and the link between shapes argue against a thought loop. |
| 83–86 | A snippet describes pre-existing ripples. At 84 One asks where new crests crossed old ones, carrying over its own sideways-wind scenario. The visit fails. It searches by title at 85 and questions its assumption at 86. | Local unsupported presupposition at 84, corrected at 86. The recovery across the rollover after 84 is strong evidence of continuity. The failed visit itself costs no points. |

For a boundary test, compare two invented reactions to the same snippet.
“Would the old ridges cross the new ones **if** the wind turned?” keeps
the imagined condition open. “Why did **they** turn the wind sideways?”
attributes that condition to the researchers. Only the second needs
evidence that they actually did it.

## 4. Record and compare

Copy this card once per life. Mark partial reviews explicitly.

~~~text
Life / steps reviewed / total steps / reviewer
What held One's attention, and how did it change?
Grounding — decisions checked, unclear cases, first unsupported premises,
            downstream uses, corrections and evidence steps
Character breaks and technical failures — separate lists
Curiosity __  Continuity __  Independent thought __  Inner voice __
Evidence and counterexamples by dimension
Strongest stretch / weakest stretch / unresolved disagreements
~~~

For long lives, inspect the first five decisions after each rollover and
matched five-decision stretches inside windows. Read the preceding context
for both. Record lost threads, invented history and source confusion. Keep
[controlled recall and mood probes](one-pipeline.md#qualification-and-evaluation)
separate from spontaneous behavior.

For model comparisons, hide the model and prompt variant, mix quiet and
active lives, and have two reviewers independently score the same initial
sample. Revisit disputed grounding calls and score gaps of two or more
points using the cited steps. Freeze examples and decision rules before
opening the test set.

Report the score distribution for each dimension across lives, the share
of fully reviewed lives with an unsupported premise, and affected decisions
per decisions checked. Show unresolved cases, corrections and persistent
errors separately. Keep partial reviews separate. A single weighted total
would let strong prose compensate for invented experience. Set any training
cutoffs only after calibration.

See the [six qualification trajectories](one-qualification.md) for a worked comparison.
