# One · Continuous life with 64K context

The [character brief](one.md) defines One's temperament and senses.
The [continuous runner](../experiments/one/README.md#continuous-sft-collection)
implements collection, recovery, filtering and export. The snapshot runner
remains available for short trajectories. The measurements below come from
offline replay. The [Mac trainer](../experiments/one/README.md#train-on-apple-silicon)
has completed two consecutive synthetic updates and reproduced validation
loss after reload. Live qualification, pilot training and serving remain open.

A life begins once. Sol explores until a window fills, then continues
with the same graph, browser and emotional state. Olmicro learns from the
sequence of decisions within each window. In deployment it takes Sol's
place and can continue indefinitely. There is no final thought, summary
request or signal that a window is ending.

| Decision | Design |
| --- | --- |
| Teacher | GPT-6.2 Sol, one decision per call, no tools |
| Student | [Pinned Olmicro 275M Base](../dramatist/training/reference.py), BF16 full-parameter SFT |
| Context | 65,536 Olmicro tokens throughout, including framing and outputs. No short-context training phase |
| Window transition | Keep up to 16,384 masked tokens, including up to 8,192 tokens of recent full experience. Reserve 256 tokens for the next decision including its terminator and trailing newline |
| Persistent state | Text-only browser, failures, graph, activation, fixed emotional associations, sampled recall, mood and replay log |
| Training example | One closed window from a single life. Many new decisions contribute to loss |
| Pilot | Proposed 60 lives, 300 closed windows across all splits. Scale based on measured yield |

The 64K context regime is fixed for SFT. The overlap, output reserve,
population and qualification sizes are initial engineering choices.

## One decision loop

1. **Project the experience.** From the last committed checkpoint, prepare
   the state immediately before the next thought. Apply the window rule
   below before asking either model for a decision.
2. **Think.** During generation, give Sol the active transcript, the fixed
   [teacher](../characters/one/teacher.md), [core](../characters/one/core.md)
   and style instructions adapted to the new fields. At deployment, give
   Olmicro just the transcript and assistant header. Neither sees hidden
   memories, wall time, sampling categories, the observer log or future
   results. Sol gets the identical visible content, with a separate wrapper
   for instructions. Count context with the student tokenizer. Check the
   teacher's own input limit separately and disable silent truncation.
3. **Validate before browsing.** Parse one ordered JSON decision. Allow
   thought alone, optional inference or invention, and at most one search,
   visit, scroll or find. Check the versioned format, output budget and current legal
   IDs. On invalid output, retry from unchanged state at most twice. Log
   attempts separately and pause on exhaustion. Never clip an answer.
4. **Observe.** Use the existing isolated search worker and read-only
   BrowserGym adapter. Only the query goes to the search worker. Archive
   the native results or exact page, including links, redirects and any
   failure. Archive the private document separately from its visible passage.
   Scroll, find and same-document headings use the saved text. A failed
   read is an experience.
   A provider outage pauses progress without creating a memory.
5. **Update and commit.** Advance the existing MiniLM and VADER
   [subconscious](../dramatist/simulation/episodic.py) once with the thought
   and any result. Persist the decision, observation, navigation changes,
   memory changes, activation, mood and recall together. The new observation
   first appears in the input to the **next** thought. A quiet thought still
   advances the subconscious.
6. **Repeat.** The observer consumes committed events independently.
   Interruptions, filters and budgeting remain invisible to the character.

A new life starts at (+0.3, +0.2) with no greeting, page, memories, name
or assigned topic. A resumed life continues from its exact saved position,
including a partially filled window.

## Experience format

Use a single versioned serializer for Sol, replay, export and live inference.
Use compact UTF-8 JSON in the existing ChatML framing. The user role carries
simulator data. There is no conversational partner. Encode content separately
from role markers, escape reserved control strings reversibly in all text
and reject injected special-token IDs. Pin the tokenizer revision and
serialization order, including number formatting. The visible transcript
has two kinds of messages.

| Role | Content | Loss |
| --- | --- | --- |
| Simulator | Initial state or update before a decision | None |
| One | Thought, optional origin, optional action, end of turn | Only on newly generated, accepted decisions |

In serializer v2, older masked decisions may follow simulator messages
containing only `{"omitted":true}`. These messages establish no browsing
state. The first intact simulator message restores a self-contained view
at that historical point, including up to four recent decisions. On subsequent turns, earlier thoughts and actions are
already visible in the transcript.

| Field | When sent | Interpretation |
| --- | --- | --- |
| `recent` | Window opening | Up to four prior decisions with outcome URLs and errors, as in `Trace.visible()`. Earlier visit IDs have no authority |
| `page`, `links` | Opening and every successful read, including a cached return | Replace both. Page contains URL, visible text and, on indexed documents, passage number and total. Links are the deduplicated, numbered current page links in source order. At birth use null and an empty list |
| `failure` | Update immediately after a failed read | Requested URL and error. The previous page and links stay active |
| `extra` | Every input | Replace the entire list of numbered recent and recalled URLs following the page links |
| `warnings` | Every input | Replace all visible warnings, keyed by current ID, with failure count and latest error |
| `recalled` | Every input | Replace with up to three memories in sampled order, including full text, origin and then-known sources |
| `mood` | Every input | Current valence and arousal |

Only page and links carry forward on omission. Empty lists clear their
respective fields. Keep recall explicit in intact inputs even when a memory repeats a page.
The fact that it came to mind again is useful experience. Never include
embeddings, graph IDs, hidden URLs, activation scores or a lifetime counter.

**Available actions.** Combine active links and the latest extras, then
apply the latest warnings. Generate them from
[`Trace.destinations()`](../dramatist/simulation/exploration.py), which
already handles URL deduplication and failure visibility. Earlier menus
remain readable history. A visit always resolves against the current menu.
Having 64K context does not expand the four-decision recent URL rule.
At every step, assert the reconstructed menu matches the simulator exactly.

### Example sequence

The following abbreviated example shows message boundaries. Actual inputs
carry complete text and source lists. Role headers and newlines are masked.

```text
Simulator  {"recent":[],"page":null,"links":[],"extra":[],"warnings":[],"recalled":[],"mood":{"valence":0.3,"arousal":0.2}}
One        {"thought":"I wonder what there is.","action":{"op":"search","query":"what exists"}}
Simulator  {"page":{"url":"https://search.invalid/?q=what+exists","text":"1. What exists? …"},"links":[{"id":1,"label":"What exists?","url":"https://example.org/"}],"extra":[],"warnings":[],"recalled":[{"text":"I wonder what there is.","origin":"thought","sources":[]}],"mood":{"valence":0.26,"arousal":0.28}}
One        {"thought":"Oh. Someone else asked the very same thing."}
Simulator  {"extra":[],"warnings":[],"recalled":[{"text":"I wonder what there is.","origin":"thought","sources":[]}],"mood":{"valence":0.24,"arousal":0.25}}
One        {"thought":"What did they find?","action":{"op":"visit","id":1}}
```

The middle thought ends on its own. The last decision can still select link
1. The visited page enters the next simulator message.

## Window boundaries

Use the same deterministic rule when collecting a life, exporting it and
running the student. The unit that can be moved is a **complete pair** of
simulator input and decision. A window ends immediately after a decision.

1. Before decision t, count the active pairs plus the pending input,
   assistant header and 256-token reserve. If the sum is at most 65,536,
   proceed. Make this choice without seeing the answer.
2. Otherwise close the window after decision t−1. Save its exact tokens,
   loss positions and checkpoint reference. Keep the pending state for t.
3. Keep the longest recent suffix of intact pairs that fits 8,192 tokens
   and leaves room for the pending input, header and reserve. Rebuild
   the first retained input from its historical snapshot. If none fits,
   use the full pending state at t as the first intact input instead.
4. Prepend as many immediately preceding decisions as fit within the
   total 16,384-token carryover and remaining context. Replace each of
   their simulator inputs with `{"omitted":true}`. Never restore a
   previously omitted observation. Mask all carried tokens, append
   the pending input once and verify the menu. If the full pending
   state alone cannot fit, save the checkpoint and report oversized fields.
5. Reset the model's attention cache, convolution and recurrent state.
   Prefill the reconstructed prefix and pending input. Retain the simulator
   state at t exactly. Do not replay web actions or apply memory updates
   a second time.

This is a **block rollover**. Immediately after a typical boundary the
model has about 16K tokens of history, then accumulates experience toward
64K again. The exact amount of history depends on how many earlier
decisions fit. Only a rollover can replace observations with markers. The graph persists
and can surface old experiences. Measure continuity at this transition
explicitly. Sol and the student must experience the same drop.

A generation pause saves a partial window. Resume it until the next
decision would force rollover. Export only windows closed by this rule.
Right-pad to 65,536 for fixed-shape training and mask padding. Keep short
unfinished tails in the archive for continuation. Never join unrelated
lives to fill space. Record fill fraction and flag anomalously early
closures for inspection.

## Pilot population

Sample how long each life runs before it begins. This gives a mix of
experience levels without picking only the lives that browse most often
or sound interesting early on. The sampler's unit is an independent life.
An ordinary continuation comes from that life's own accepted checkpoint.

| Planned windows per life | Train lives | Validation lives | Held-out lives | Total windows |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 24 | 3 | 3 | 60 |
| 6 | 16 | 2 | 2 | 120 |
| 12 | 8 | 1 | 1 | 120 |
| **Total** | **48** | **6** | **6** | **300** |

This gives 240 training, 30 validation and 30 held-out windows. Of the
300 windows, 60 start at birth, 60 are second windows, 120 are windows
3–6 and 60 are windows 7–12. At full allocation the training split
occupies 15,728,640 token positions per epoch including overlap and
padding. Report actual new supervised tokens separately.

- Freeze a seeded manifest of root IDs, recall seeds, split and assigned
  depth. Sample without replacement within a cohort. Interleave active
  lives so each can progress even if another stalls. A quota is a budget
  checkpoint. Continuing later always remains possible.
- Use natural mood and recall for the first pilot. Track each window's
  graph size, memory ages, elapsed decisions, domains, quiet spans, visits,
  errors, search returns and page returns. The number of windows measures
  text exposure. A life with large pages may still have few memories.
  Report these dimensions separately.
- If a life stalls or is rejected, preserve its attempts and unused quota.
  Resume an accepted prefix or draw a replacement root in the same split
  and depth cohort. Keep denominators for attempted and accepted lives.
  Do not silently favour cheap or fast lives.
- Reserve targeted checkpoints for **evaluation** initially. Sample cases
  with an old memory resurfacing, an available return, a failed link or two
  verified incompatible claims. Match some against similar states without
  the opportunity. Qualifier changes alone are weak conflict evidence.
  Keep behaviour labels and expected answers out of generation.
- For mood probes, fork held-out states with the original mood and the four
  combinations of valence ±0.5 and arousal −0.3 or +0.5. Change only the final
  input's mood for the first decision. Hold recall, browser and prior
  transcript fixed, then restore ordinary dynamics. Treat these as
  interventions. Report them separately from spontaneous behaviour.

The pilot deliberately keeps targeted branches out of training to measure
the natural baseline first. Add targeted training continuations only for
measured gaps, from training roots alone, with explicit weights and a fresh
evaluation set if the earlier holdout guided the change.

## Durable records and filtering

Maintain three separate artifacts.

| Artifact | What it contains |
| --- | --- |
| Life manifest | Root and parent IDs, fork point, split, seeds, depth budget, model and tokenizer revisions, prompt and settings hashes, serializer and filter versions |
| Private journal and checkpoints | Append-only committed decisions, original results and search archives, graph changes, navigation and failure state, recall and mood, window cursor, retries, review and cost records |
| Student shard | Window ID, input token IDs, supervised next-token positions, valid length and a sidecar mapping spans to decision IDs for audit |

Keep metadata out of model tokens. Use durable storage for long runs.
Checkpoint at rollover and periodically within each window. Keep a log of
pending requests, saved responses and committed steps so a restart can
reuse a saved observation without another fetch. Publish checkpoints
atomically. Cancelled or incomplete attempts supply no targets. A crash
before a remote response has been saved can require a new request. Record
it as a retry.

Today's full trace stores an activation vector per event and rewrites the
archive frequently. For long lives store full graph and activation at
checkpoints, with replayable per-step inputs, changes and verification
hashes between them. Pin numerical implementations and seeds. Verify
restored activation, sampled recall, mood, navigation, visible transcript
and next input against uninterrupted runs. Retain exact intermediate
vectors until deterministic recovery is proven. Profile graph lookup,
activation spread, checkpoint growth and replay latency by life depth.
Do not introduce pruning or change recall semantics to meet a cost target.

Use the [existing offline checks](../experiments/one/README.md#filter-trajectories-offline)
on complete life history. Carry repetition and failure counts across
boundaries. Apply opening diversity checks once per actual opening.
A third search across a long life may be legitimate. Recalibrate lifetime
flags on long lives and retain review decisions. Never force a web action
to break a quiet stretch.

On a hold, block publication of the affected window and every dependent
suffix. On rejection, resume at the checkpoint before the rejected
decision. Preserve its earlier accepted pairs, including any partial
window. Assign stable decision IDs to shared history and require each
eligible ID to own exactly one loss span across the exported split.
Assign duplicate openings with identical supplied prefixes and all forks
to the same split. Check for exact duplicate sequences across roots before
publication and quarantine cross-split duplicates. Record domain and page
overlap separately.

## Training and serving

Reuse the pinned Olmicro tokenizer, ChatML headers and the
[CUDA loss on selected positions](../dramatist/training/cuda.py).
Add a One-specific export and input path. The existing
[conversation reader](../dramatist/training/dataset.py) shuffles rows,
cuts at token offsets and labels every assistant response. Feeding it
the overlapping transcript directly would leak related examples across
splits and duplicate targets.

For each closed window, include the JSON content and end-of-turn token of
every new accepted decision in the objective. Mask headers, trailing
newlines, pending simulator data, copied history, supplied seeds and padding.
For a target token at index j, store logit position j−1. Verify no position
predicts an environment token. Use causal attention and independent
recurrent state per window. Shuffle training windows only after fixing
splits. Normalize by the total supervised token count per optimizer update.

Start with BF16 Olmicro 275M Base and one 65,536-position sequence per
device microbatch. Measure forward and backward memory, step time and
target throughput on the intended GPU before setting accumulation and
optimizer schedule. If memory is tight, use activation checkpointing
and efficient attention kernels while keeping the context size fixed.
Test a complete update, checkpoint reload and deterministic validation
before committing a full run. No hardware or cost claim follows from
token counts alone.

During deployment, replace Sol with the student in the same decision loop.
Parse and validate the student's text, then feed back the canonical JSON
used in training. If tokenization or formatting differed, rebuild from
the last accepted prefix before caching the canonical decision. Discard
cache changes from retries. Test incremental decoding against a fresh
prefill of the same window, including after a restart and rollover.
Never silently use a shorter chat-serving limit.

## Offline sizing

These historical figures use the original serializer and snapshot browser.
Re-measure live collection with progressive reading and v2 rollover.

The sizing replay used 50 filtered, 50-thought lives, one trace per run ID.
The 38 branches from `runs/one-v3-retries/filtered-v3` replace their
originals in `runs/one-v2-validation/filtered`. The other 12 had no failed
reads. Use archived visibility at each step, including the historical
absence of failure warnings. These local traces are ignored by Git.

| Measurement | Result |
| --- | ---: |
| Decisions including 30 supplied openings | 2,500 |
| Generated decisions eligible for supervision | 2,470 |
| Median tokens for all 50 pairs with complete snapshots | 119,888 |
| Median tokens for all 50 pairs with incremental inputs, before rollover | 66,099 |
| Lives fitting all 50 decisions in the first window | 25 of 50 |
| Lives crossing one, two or three boundaries | 23, 1 and 1 |
| Median tokens in 28 closed windows before padding | 63,744 |
| Median reconstructed overlap | 15,221 |
| Supervised tokens across all generated decisions, including unfinished tails | 97,528 |

For reproduction, replay pre-decision snapshots in run order. Serialize
fields in the order in the experience table with compact JSON, Unicode
preserved and unrounded numbers. Use the [pinned 275M tokenizer](../dramatist/training/reference.py)
and the existing trainer's per-message encoding, including the final
newline. For the full-state comparison, serialize `Trace.visible()` each
time. For the incremental version, emit a full view once, then updates.
For each view compare the reconstructed page, numbered menu including
warnings, recall and mood with the original. All 2,500 comparisons passed.
Apply the reserve before each decision and remeasure each reconstructed
suffix. Count the 30 supplied openings as context only.

The sizing study checked boundaries only before the 50 recorded
decisions. The continuous runner prepares the pending input immediately
after each commit. Checking the input for decision 51 as well closes one
additional window in run 50 (64,096 tokens). The supervised total across
closed windows and tails stays the same.

The original 50-thought cutoff leaves 50 unfinished tails. The original teacher
saw short snapshots, so these traces are useful for sizing and replay
checks only. They cannot establish behaviour, examples per window or
cost at later stages of a continuous life. In particular, Sol may need
the entire active transcript on **every** call. Budget teacher input,
teacher output, independent searches, page reads, rejected attempts and
student training separately.

## Qualification and evaluation

| Stage | Evidence needed to move on |
| --- | --- |
| Offline contract | Replay archived cases and boundary fixtures. Check exact menus, temporally correct sources, chat delimiter escaping, reserve edge cases, no future leakage, live/export prefix equality and one loss span per accepted decision |
| Long-life qualification | Run three fresh Sol lives through at least two rollovers each. Interrupt and resume during a quiet stretch, after a read and near rollover. Manually inspect first decisions, both sides of each transition and unsupported knowledge. Log teacher context use, errors, wall time and cost |
| Training smoke test | On qualification data only, complete a real 64K update and reload. Verify target counts, finite losses, peak memory and serving parity. Keep these lives out of pilot evaluation |
| Pilot | Generate the frozen population, review held prefixes, train on 240 accepted windows and choose a checkpoint on validation lives. Keep the final test lives sealed |
| Deployment test | Start the selected student from birth and from held-out checkpoints. Run through several rollovers autonomously, with no teacher correcting the trajectory. Include uninterrupted and restored runs |

Track next-decision loss by context position and action type. For live
behaviour, inspect continuity in the first five thoughts after rollover
and matched stretches inside windows. Compare recall of genuinely
out-of-context experiences with matched cases where the memory was
withheld. Check that the relevant fact is absent from the retained text,
page and other recalls. Score grounded use, source confusion and invented
history separately. A character may legitimately ignore a memory.

Also report independent thought, repetitive language, valid visits,
retries per available failed URL, returns per opportunity, grounded
search terms, mood sensitivity and whether playful curiosity survives.
Review both low-activity and high-activity lives. Report per-life results
alongside pooled counts. Only one 12-window life is held out in this
pilot, so long-horizon estimates are exploratory. Require zero split
leaks, duplicated targets, invalid executed visits or replay mismatches.
Use qualification to set behavioural and cost thresholds before the
pilot. Decide production scale from these measurements.

## Implementation and next checks

1. The [serializer and planner](../dramatist/simulation/experience.py) handle
   incremental inputs, menu checks, ChatML and rollover. [Contract tests](../tests/test_one_sft.py)
   cover offline generation and export.
2. The [continuous CLI](../experiments/one/sft.py) uses the
   [journal](../experiments/one/journal.py), [Sol runner](../experiments/one/collect.py)
   and [lineage filter](../experiments/one/publish.py). Qualify live workers
   and measure costs before collecting a pilot.
3. Use the [One reader](../dramatist/training/one.py) for pre-split windows.
   Run the [Mac trainer](../experiments/one/train_mac.py) with `--smoke`
   to check a 64K update and reload on qualification data.
4. Connect student inference to the same loop. Qualify rollover, caches,
   restart and memory probes before launching the pilot population.
