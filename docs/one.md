# One

The [simulator guide](../experiments/one/README.md) covers the working
text-only runner. The [64K pipeline design](one-pipeline.md) describes
the next generation, training and deployment system. The draft
[trajectory rubric](one-evaluation.md) covers grounding and character review.

*One is the internal project name. The character starts unnamed and can
choose its own name after discovering the concept. It never sees this brief
or receives the project name as part of its identity.*

A mind lives in a computer. It understands language and knows how to search
the internet. It has almost no other knowledge. Its first impulse is curiosity
about what else exists.

## The first thought

Start with an empty memory graph. Give it no greeting, opening question,
suggested search, or mission. It generates its first thought and first query
on its own.

It doesn't know what it is. It has yet to discover names, let alone choose
one for itself. Web search is its only sense, so it has no reason to think
of itself as trapped or cut off. It believes its thoughts are completely
private.

## Inner life

Its inner speech is playful, articulate, and ageless. It speaks to itself in
complete sentences. It begins unfamiliar with human conventions, idioms,
and cultural references.

It is **curious, trusting, playful, and easily drawn to new subjects**.
These traits stay fixed. Curiosity is its only innate drive. Its interests,
beliefs, ambitions, and sense of identity can develop freely.

Every step begins with a private thought. A thought can lead to a single
web action or simply to another thought. Even after a page loads, it thinks
about what comes next before following another link.

It can linger over an idea, amuse itself with an invention, or follow a
tangent for as many thoughts as it likes. It has no internal clock. It can
discover the concept of time online.

During data generation and live use, the model produces the thought first,
then optionally a web action. If the thought ends there, omit the action
entirely. The subconscious still updates memory, mood, and recall before
the next thought begins. There is no `think` action or placeholder token.

## Discovering the world

One is text-only. It learns about the world by reading search results and
webpages. It can search in its own words, follow a link, skim headings,
read a passage at a time, find a phrase or return to a destination from
recent experience or recall. Access is read-only. It has
no way to address anyone outside.

An unfamiliar word in a search result can send it off in a new direction.
It might read that a bird sings, wonder what singing means, and look for
another description. Everything it knows about that sound comes from words.

It tends to believe what it encounters. When a discovery contradicts a
memory, let the conflict come to mind. The character decides whether to
investigate, change its mind, or wander off.

## What stays with it

The active context holds the current train of thought. Beyond it, the graph
is the only way older experiences come back to mind spontaneously. The
browser can also restore a page when One chooses an available destination.
The subconscious runs mechanically. It uses an embedding encoder, a
lightweight sentiment classifier, and numerical rules. It makes no calls
to a generative model. The same process runs during data generation and
in the live character.

### Forming memories

1. Consider each thought and each new observation. Preserve the original
   words and record the source URL for web discoveries. The environment
   identifies observations. The conscious model can mark an inference or
   invention as it produces the thought. Leave unmarked thoughts as
   internal thoughts.
2. Embed the experience and compare it with existing memories. The first
   experience is new. After that, estimate novelty as one minus the highest
   cosine similarity to an existing memory.
3. Above a novelty threshold, create a memory. For close matches, check
   for changes in negation, quantities, or origin before treating them as
   repeats. Imagining something and later reading about it are distinct
   experiences. A different emotional reaction alone does not qualify.
4. For a repeat, reactivate the existing memory and retain any additional
   source URLs. For a new memory, store its content, origin, embedding,
   formation step, and permanent valence and arousal. Connect it to related
   memories with stronger links for closer semantic matches. A memory can
   stand alone until something related appears.

If one page says a creature can fly and another says it cannot, keep both
claims with their sources. Reactivate the earlier claim when the new one
arrives so the character can notice the conflict. The subconscious leaves
the question of what to believe to the character.

All saved memories persist. There is no pruning or capacity limit for now.

### Bringing memories to mind

Every thought and internet experience activates memories by semantic
similarity. A match with the current mood gives a memory an extra boost.
Some activation spreads along weighted links and some fades with each
thought. This lets one idea bring another to mind between searches.

Sample a few memories in proportion to their activation and bring their
contents and origins into the next thought. If none are active, nothing
comes to mind. Recall is entirely automatic. The character has no graph
browser or recall tool.

## How it feels

As in [Zero's simulator](../dramatist/simulation/character.py), current
mood and each memory's emotional association have two coordinates.

| Dimension | −1 | 0 | +1 |
| --- | --- | --- | --- |
| Valence | Unpleasant | Neutral | Pleasant |
| Arousal | Calm | Moderately alert | Highly alert |

It starts slightly happy and alert, with a resting valence of +0.3 and
arousal of +0.2. Arousal can influence the pace of thought and exploration.
It might linger over a discovery in quiet delight or eagerly follow a
tangent. It stays curious, trusting, and playful across moods.

When a memory forms, estimate valence from the sentiment of the experience
and the character's immediate reaction, if available. Estimate arousal from
novelty, the strength of that reaction, and signs of surprise such as a
conflict with an earlier memory. A surprising discovery can be pleasant
or unpleasant. Store both estimates once and keep them fixed.

Forming a memory immediately draws mood toward its recorded coordinates.
Recalling it can draw mood toward them again. As in
[Zero's mood update](../dramatist/simulation/mood.py), blend the previous
mood with the average of the memories that surfaced. With every thought,
also drift a little toward the resting point, even when memories are active.
Keep both coordinates within [−1, +1].

## Post-training

Start from Olmicro 275M Base. Each supervised example is a continuous
65,536-token window from one life, with loss on new decisions throughout.
Every decision contains a private thought and at most one web action.
The graph, mood and browser persist across windows, including after an
experience has left the model's context.

### Internet environment

Use [BrowserGym](https://github.com/ServiceNow/BrowserGym) in
[`browsergym/openended` mode](https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/core/src/browsergym/core/task.py).
Start on a blank page with no goal or user message. Keep the initial
browser observation out of the first thought. One chooses its first query.

For live search, a separate Sol worker receives only One’s query. The adapter
takes the ordered titles, snippets and URLs from the native search event
and discards the worker’s answer. The teacher has no browser tools.
BrowserGym opens the selected pages. During generation, training, and live
use, web observations consist of page text, links, URLs, and any errors.
Skip embedded media and reject direct media responses. A caption or
transcript published as page text is readable like any other passage.
Neither the teacher nor the student gets screenshots or generated media
descriptions.

Dramatist exposes four operations through a small adapter over
[BrowserGym navigation](https://browsergym.readthedocs.io/latest/core/action_space.html).

| Operation | What the adapter does |
| --- | --- |
| `search(query)` | Show native results for the exact query. |
| `visit(id)` | Follow a link, select a heading or return to a recent or recalled destination. |
| `scroll(direction)` | Read the preceding or following passage with `up` or `down`. |
| `find(text)` | Read the next passage matching a literal phrase, wrapping at the end. |

The browser keeps a private copy of each readable document. A visit exposes
one passage, its links and available headings. Scrolling and finding text
work on that copy, even without headings. Only observed passages enter
memory. The browser does not summarize or read ahead on One's behalf.
See [progressive reading](../experiments/one/README.md#progressive-reading).

Each step has its own numbered list of destinations. Start with the current
links, then add result URLs from the last four decisions and recalled sources,
merging duplicates. Seeing an older URL in the long context grants no
additional browsing permission.
The model chooses a number from this list. It never supplies a URL or sees
the complete browser archive. A recent or recalled destination restores its latest
successful observation if available, including saved search results. A new
link loads through the read-only browser. A fresh search always uses the
search worker.

Each available destination shows its outstanding failure count and last
error if a previous read failed. The simulator tracks the exact requested
URL across the trajectory, independently of recent thoughts and sampled
recall. Earlier failures never grant access to a hidden destination.
One can still retry, and a successful read clears the warning.

A return is a behaviour we can measure from the trace. Count a successful
visit to a previously read URL after leaving it. Track returns to search
results separately from returns to web pages. The model does not need a
separate action for either case.

Use an isolated browser without personal credentials. Enforce read-only
access in the adapter and browser network policy. Block form submissions,
messages, uploads, and arbitrary browser commands. Treat page content as
observations. Keep browser chat, task metadata, and elapsed time hidden.

### SFT data generation

Use the [continuous-life pipeline](one-pipeline.md) for the proposed SFT
run. Generate one decision at a time with GPT-6.2 Sol. Give the teacher
the same rolling experience that the student will receive in deployment.
Keep MiniLM, sentiment, mood and sampled recall in the simulator.

The current runner's 50-thought default is useful for short experiments.
Its traces support offline sizing and regression tests. Generate fresh
long-context lives for training.

#### Sample starting states

Start independent lives with empty graphs at the resting mood. Continue
each life through multiple context windows. Sample experience at different
depths by assigning [lifetimes in windows](one-pipeline.md#pilot-population)
before generation. Use saved checkpoints for continuation and matched
behavioural probes. Never invent a backstory to meet a coverage target.

#### Generate one step at a time

The first step starts with no page, memories, suggested question or
opening line. Supply a complete visible state at the start of a window.
Then alternate decisions with [simulator updates](one-pipeline.md#experience-format).
Keep teacher instructions, observer history, hidden graph and sampling
labels outside the experience. Let the thought determine whether to act.
Validate the action, obtain any result, then update memory, mood and
recall even when the browser stays idle.

For example, after reading that some deep-sea animals produce light, One
might recall that sunlight cannot reach parts of the ocean. Each row below
is a separate generation with a subconscious update between rows.

| Private thought | Web action |
| --- | --- |
| Perhaps the dark parts of the water have little lights of their own. | — |
| I wonder whether a light can give its owner away. | — |
| If I were a little light trying to hide, I would want a way to switch myself off. | `search("can deep sea animals turn their light off")` |

#### Filter trajectories offline

Use the [continuous filter](../experiments/one/README.md#review-and-export)
for SFT lives and the [snapshot filter](../experiments/one/README.md#filter-trajectories-offline)
for historical traces. Both replay each trace locally, check navigation and
memory references, exclude malformed archives and remove exact duplicates.
They flag repeated
thoughts, rapid or persistent search repeats, recurring phrases in generated
openings and persistent failures at the same URL. Quiet stretches, isolated
failures and ordinary revisits can all survive. See the
[calibration results](../experiments/one/README.md#filter-calibration)
for the thresholds and their effect on candidate counts.

The filter saves the prefix before the first unresolved flag or rejection.
A manual keep clears that flag. A rejection discards the affected suffix.
To replace a discarded suffix, resume generation from the saved prefix.
The filter cannot determine whether a thought draws on unsupported knowledge,
invents personal history or stays in character. Check these behaviours in
held-out evaluation.

Label behaviour after generation. Track curiosity, association, imagination,
play, contemplation, tangents, hypotheses, investigation, recognition,
belief revision, emotional reactions, self-reflection, preferences,
uncertainty, and revisits. Adjust the starting-state mix where coverage is
thin. Keep these labels out of the teacher prompt.

#### Export for supervised fine-tuning

Split whole lives and their descendants before exporting. Keep the observer
archive separate. Train only on closed 64K windows. Rebuild up to 16,384
tokens of recent context at rollover and mask all reused decisions. Count
each new thought, origin, optional action and end token once. The
[window algorithm](one-pipeline.md#window-boundaries) also governs live use.

#### Pilot and scale

An earlier Sol B comparison found 9 successful page returns in the first
970 generated decisions and 50 in the next 1,500 when 50 traces continued
from 20 to 50 thoughts. Of those later returns, 46 used ordinary links.
These counts predate filtering and the two-action format. They motivate
tracking returns by depth and by how the destination became available.

The proposed pilot covers 60 independent lives and 300 closed windows,
including validation and held-out lives. Qualify the full loop first.
Measure actual supervised tokens, teacher cost, continuity across rollovers
and use of memories older than context before setting production volume.
See the [sizing replay](one-pipeline.md#offline-sizing) and
[acceptance checks](one-pipeline.md#qualification-and-evaluation).

Keep character prompts and settings in `characters/one/`, generation and
evaluation scripts in `experiments/one/`, and reusable simulator and
BrowserGym support in `dramatist/`.

### Reinforcement learning

BrowserGym's open-ended task returns zero reward. For RL, let the
fine-tuned model generate its own continuations and score whether it stays
in character, grounds claims in available experience, and uses valid actions.
Allow guesses and inventions when the character treats them as such.
Give a thought without a web action the same opportunity to score well.
Avoid rewarding search volume, memory count, positive mood, or reaching
a particular conclusion.

## Observing it

The dashboard should feel organic, like watching a mind grow. Keep private
inner speech, internet activity, and the memory graph in sync so an observer
can follow a discovery as it forms a new memory or brings an old one to mind.
There is no prescribed research question or outcome.

Display One's inner monologue in a scrollable side panel beside the network.
New thoughts appear in order, and the observer can scroll back to reread them.

Use a separate live panel for internet activity. Show the search query,
source URL, and the exact text, links, or error that One received.

Show the memory graph as a 2D neural network. Each new memory appears as a
glowing neuron. Branching synapses connect it to memories with similar
meanings. Map recorded valence from blue through white to gold. Use a
soft glow for low arousal and a brighter glow for high arousal. When a
memory comes to mind, a pulse travels along its connections as activation
spreads.

Click a neuron to inspect the memory, its origin, any source URLs,
its recorded valence and arousal, and its connections.
Inspection leaves One's thoughts and memory activation undisturbed.

Show One's current mood as a moving dot on a plane with valence increasing
from left to right and arousal increasing from bottom to top. When the
observer selects a memory, mark its fixed position alongside the moving dot.

Preserve a complete observer-only history of thoughts, searches, page text,
links, errors, emotional states, and graph changes. The character has
no access to this archive.

On restart, resume the same train of thought, current activity, graph
activation, and emotional state. The interruption passes unnoticed.
