# One simulator

One explores the web through text alone. The [One plan](../../docs/one.md)
describes the character. Use the continuous runner for [64K SFT
collection](../../docs/one-pipeline.md). The [snapshot runner](#run-an-autonomous-trajectory)
remains available for short experiments and historical comparisons.

## Evaluate Inkling 2 Mini

For a paired 50-decision [prompt comparison](../../docs/one-inkling.md),
use the Chromium setup below, install the `one` and `inkling` extras and
sign in to Tinker. Both commands use the free Inkling sampler. They can
send queries to the isolated Sol search worker and visit public pages.

```sh
python -m experiments.one.inkling runs/inkling-original --life 3 --baseline
python -m experiments.one.inkling runs/inkling-revised --life 3
```

Choose the same qualification seed with `--life 1`, `2` or `3` (default).
Each directory holds one independent life. Repeat the command to resume.
After three invalid responses, add `--retry-invalid` for three more
attempts from the saved state. Use a new directory if the prompt changes.
The [reminder](../../characters/one/inkling.md) follows the transcript
only in Inkling's input. The original prompt and Sol collection stay
unchanged. Inkling can reach its own token limit before the student.
The journal records those earlier context changes for replay.

Keep the directory private. Review `trace.json`, `flags.json` and the
attempts in `journal.db` with the [rubric](../../docs/one-evaluation.md).
These are evaluation runs. Keep them separate from SFT exports.

## Continuous SFT collection

Use the Python, Codex and Chromium [setup below](#run-an-autonomous-trajectory).
Only `generate` calls Sol. With `--web` on the plan, generation also sends
queries to an independent search worker and opens public links. Omit
`--web` for a thought-only experiment. Planning and filtering are local.

```sh
python -m experiments.one.sft plan runs/one-qual --web
python -m experiments.one.sft generate runs/one-qual --limit 6
python -m experiments.one.sft generate runs/one-qual
python -m experiments.one.sft filter runs/one-qual --output runs/one-review-1
```

The default qualification cohort has three independent lives with two
closed windows each. `--population pilot` on a fresh plan assigns 60
lives to 240 train, 30 validation and 30 held-out windows. Use a separate
run for qualification. The seeded plan freezes splits, depths, recall
seeds, prompts, settings, model and tokenizer identifiers and library
versions. `--seed` defaults to 60704. A run has one writer at a time.

* `--limit` caps new committed decisions across all lives in that invocation.
  Without it, generation runs to the planned depth, interleaving lives.
  Repeating the command resumes partial windows. `--extra-windows N`
  sets the target to the original depth plus N. A paused life leaves the
  others running and causes a nonzero exit. After three invalid answers
  the decision stays paused until `--retry-invalid`.
* Generation loads the pinned Olmicro tokenizer from Hugging Face.
  Filtering uses the cache offline. Both accept `--tokenizer /path/to/tokenizer.json`
  and verify the file hash. The separate `--teacher-input-bytes` plan
  setting defaults to 300,000 UTF-8 bytes including instructions. Set it
  to a conservative limit for the worker. It is a local guard. The Sol
  CLI reports usage after the call and does not expose an exact preflight
  token count. The runner rejects reported truncation, unexpected tool
  events and missing usage. Live long-context behavior still needs qualification.
* `manifest.json`, `journal.db` and `searches/` are private. Keep them
  together. SQLite stores attempts, responses, observations, branch pointers,
  event deltas, activation vectors, checkpoints every 25 steps and at rollover,
  closed windows and review decisions. Recovery replays the active lineage
  from birth and verifies checkpoints and encoded windows. A saved response
  or observation is reused after interruption. A request interrupted before
  saving its result may run again.
* The [teacher style](../../characters/one/continuous.md) explains the active
  menu. The same [serializer](../../dramatist/simulation/experience.py)
  builds teacher experience and student input. A window closes when the
  next input and 256-token reserve would exceed 65,536 tokens. No extra
  call is needed to check that boundary. Up to 16,384 masked tokens
  carry over. Recent pairs keep full observations within 8,192 tokens.
  Older decisions can fit alongside them with omission markers in place
  of simulator messages. The first intact input restores the complete
  visible state. Closed training examples never change.
* Serializer v2 and the new prompts require a fresh continuous journal.
  For older snapshot runs, use `--from-trace` with a fresh output directory.
  Archived pages without a document index retain their original view.

### Review and export

Each filter run writes a fresh directory. `summary.json` includes window
fill (flagged below 90%), coverage, quotas, request counts, reported teacher
tokens, domain and URL overlap and per-decision outcomes. `queue.jsonl`
contains the visible snapshot and decision for each unresolved flag.
The [offline checks](#filter-trajectories-offline) run across the whole
active history. An unresolved flag blocks its window and later windows.
Review for grounding and voice separately. The lifetime search threshold
still needs calibration on long lives.

Save a JSON object mapping decision IDs to `"keep"` or `"reject"` and run

```sh
python -m experiments.one.sft filter runs/one-qual --verdicts verdicts.json --output runs/one-review-2
python -m experiments.one.sft generate runs/one-qual
python -m experiments.one.sft filter runs/one-qual --output runs/one-review-3
```

Verdicts persist. Supply only new decisions on later passes. A keep
clears that decision. **A rejection creates a new active branch** immediately
before the rejected decision, preserving the earlier partial window, split
and seed. The original suffix remains in SQLite. Generate again to replace
it. A stale or conflicting verdict or failed journal verification stops
publication. Exact duplicate lives and windows across splits quarantine
both copies and dependent windows. Within a split, the first copy wins.

Each nonempty split gets its own JSONL shard. Only closed, accepted
windows appear. Use the latest export on its own. Successive exports
include previously eligible windows. `spans.jsonl` maps stable decision
IDs to half-open logit ranges. The [One reader](../../dramatist/training/one.py)
yields padded token IDs and next-token logit positions. For every position
`p`, the label is `ids[p + 1]`. Headers, simulator text, overlap,
trailing newlines and padding are masked. Only the new decision JSON
and its end marker contribute to loss. Keep qualification data separate
from pilot splits and leave held-out data sealed during model selection.

## Train on Apple Silicon

Use Python 3.12 on an Apple Silicon Mac with Metal. Install the training
dependencies with `uv pip install -e '.[one,train]'`. Give the trainer a
single **filter export directory** containing `summary.json` and the
accepted shards. Keep the private journal and earlier exports separate.

First, check a qualification export with at least two closed windows.
The plan checks the tokenizer, window signatures, decision counts and
loss masks. It can fetch the pinned tokenizer but loads no weights,
starts no W&B run and writes no checkpoint.

```sh
python -m experiments.one.train_mac runs/one-review-3 --smoke --plan-only
WANDB_MODE=disabled python -m experiments.one.train_mac runs/one-review-3 \
  --smoke --output runs/one-mac-smoke
```

`--smoke` trains once on the first qualification window, evaluates the
second and reloads the saved checkpoint to repeat that loss. A successful
check writes `smoke.json`. These two windows can belong to the same life.
This checks the training path and gives no estimate of generalization.

For a pilot export with both `train.jsonl` and `validation.jsonl`, use

```sh
python -m experiments.one.train_mac runs/one-pilot-review --plan-only
WANDB_MODE=offline python -m experiments.one.train_mac runs/one-pilot-review \
  --output runs/one-mac-pilot
```

Check the accepted counts in the plan. A partial export trains only on
the windows it contains. The trainer never opens `heldout.jsonl`. It shuffles
only training windows and preserves each 65,536-position input, including
masked overlap. Each microbatch has one window. `--batch-size` sets the
number accumulated per update (default 1). Gradients are normalized by
the total number of new supervised tokens.

The initial settings are one epoch, peak rate 5e-5 and seed 42. Override
them with `--epochs`, `--learning-rate` and `--seed`. `--max-steps` caps
updates and shortens the warmup and cosine schedule. Use a fresh output
directory for each run. The [MLX trainer](../../docs/training.md#training-settings)
updates all 275M parameters in BF16 with FP32 master weights and AdamW
state. It downloads the pinned base or verifies a local copy given by
`--model`. It prints step time, memory, throughput and loss and follows
the usual [W&B settings](../../docs/training.md#training-metrics).

Allow about 533 MiB per standalone checkpoint plus room for the base,
logs and macOS swap. Each epoch writes `epoch-N`. A mid-epoch cap writes
`step-N`. These are model exports without optimizer recovery state.

### Mac performance

Use the [Codex research prompts and benchmark CLI](autoresearch/README.md)
to compare implementations on fixed synthetic workloads without changing
the training recipe or reading pilot data.

For full windows the trainer reuses the forward results of both full
attention layers during backpropagation. It recomputes their feed-forward
parts. In the eight DeltaNet layers, MLX evaluates the eight independent
heads in pairs, then concatenates them in their original order before
the output projection. Every head sees the full window. The parameter
shapes, saved checkpoint layout and inference path stay the same.
The trainer uses the existing MLX and MLX-LM kernels. Its 5 GiB MLX
memory setting guides scheduling and actual peak usage can exceed it.

A synthetic 65,536-position update with 2,289 supervised tokens on a
16 GB M4 took 111.6 seconds with whole-block recomputation and 94.7
seconds with the changes above. Peak MLX memory was 12.5 and 11.8 GB
respectively. Both runs started from the same base and had identical
initial loss. Grouping the BF16 operations changes rounding during the
backward pass. Post-update loss on the second synthetic window was
0.42759 and 0.42781 respectively. Each checkpoint reproduced its own
loss after reload. These timings exclude validation and saving.

A repeat with two consecutive synthetic updates took 102.1 seconds
and 131.3 seconds. The second update retained the FP32 master weights
and AdamW state. Peak MLX memory reached 15.1 GB and macOS used swap.
Available disk space fell from 3.6 GiB to about 620 MiB during the run.
The first-step comparison does not establish sustained throughput or
training quality. Check free space and memory pressure before a pilot.

## Run an autonomous trajectory

Use Python 3.12 with the project virtual environment active and a signed-in
Codex CLI with access to `gpt-6.2-sol`. This uses Codex quota. Sol receives
the character instructions and visible state, including recent thoughts,
recalled memories, mood and any page text. With `--web`, each search uses a
separate Sol process and additional Codex quota. Only that process has native web search enabled. The teacher
cannot browse ahead. Opening links sends requests to public websites.

```sh
uv pip install -e '.[one]'
export PLAYWRIGHT_BROWSERS_PATH="$VIRTUAL_ENV/browsers"
python -m playwright install chromium
python -m experiments.one.run --output runs/one-first --web
```

The first decision has no page, memories, greeting or suggested query.
Each accepted decision prints an event as JSON and updates `trace.json`.
Omit `--web` for a thought-only run. Invalid decisions get up to three
attempts in total. Model or browser process failures stop the run.
A failed page load is an observation. Search worker failures stop the run
before committing that decision.

The step limit counts all thoughts including the saved prefix and quiet
steps. To finish an interrupted run, repeat its command with `--resume`.
Increase the limit to continue past 50. The runner checks the saved teacher
prompt, model and browsing mode in `teacher.json`. To continue a 50-step
snapshot for another ten thoughts without modifying it, branch to a fresh
output directory.

```sh
python -m experiments.one.run --from-trace runs/one-first/trace.json \
  --output runs/one-branch --steps 60 --web
```

## Compare independent first thoughts

The [teacher prompt](../../characters/one/teacher.md) limits Sol to the
experience in the visible state. It precedes the core and style instructions
and applies to search terms as well as thoughts.

```sh
python -m experiments.one.first_thoughts --output runs/one-starts --count 20 --workers 3
```

Each sample starts from an empty graph at the same resting mood. Sol can
choose a search, but the probe stops before browsing or writing memories.
The output directory holds the shared prompt in `teacher.json` and one
numbered JSON file per sample. Rerun to fill missing samples. Use a new
directory for a fresh batch or when changing the prompt.

## Screen Sol openings with Inkling

The separate seed pilot uses the `one` and `inkling` extras, a signed-in
Codex CLI and Tinker access to the free Inkling-2-Mini sampler. Use the same
Chromium setup as above. The first command asks Sol for three alternatives
in each of ten families. It prints them and saves the request and response
in `sol.json`. Repeating it reads the existing options.

```sh
python -m experiments.one.seed_pilot --output runs/one-pilot
```

Choose one option per family in the printed order. This example starts
50 live trajectories and locks the selected lines in `seeds.json`.

```sh
python -m experiments.one.seed_pilot --output runs/one-pilot --select 1 2 1 1 2 2 3 3 1 3
```

Each opening is step 1 on five empty graphs, with recall seeds 60704–60708.
Inkling generates steps 2–50 by default, including all optional actions, at
temperature 0.8 and effort 0. Only the isolated Sol search worker uses live
search. Inkling sees the resulting page through the usual state. Count the
49 generated decisions when evaluating each run. Use `--steps N` to change
the total, including the supplied seed.

Each `candidate-NN/run-N/` has a teacher configuration, a checkpointed
trace, raw samples with input hashes, and archives for any searches. The
pilot allows up to nine attempts for a malformed or unavailable decision.
Rerun the same command to resume interrupted runs with the same pending
decisions. Use a fresh folder for different selections or settings.

## Try a quiet stretch

From the checkout with the Python 3.12 virtual environment active, run

```sh
uv pip install -e '.[one]'
python -m experiments.one.run --stdin --output runs/one-quiet <<'END'
{"thought":"I can make a word longer just by thinking it twice."}
{"thought":"Perhaps a very long word could fold up.","origin":"invention"}
{"thought":"I quite like the folded part."}
END
```

The first line of stdout contains only empty recent and recalled lists and
the resting mood. Each subsequent line is the state for the next decision.
The first thought loads Dramatist's pinned MiniLM encoder, downloading it if
uncached. VADER supplies local sentiment. No web search occurs during this run.

## Try the browser

Install the matching headless Chromium in the virtual environment. Keep the
export in effect when running the browser or its integration test.

```sh
export PLAYWRIGHT_BROWSERS_PATH="$VIRTUAL_ENV/browsers"
python -m playwright install chromium
python -m experiments.one.run --stdin --output runs/one-quiet --resume --web
```

Supply a decision on each line. For example,
`{"thought":"Does a word have folds?","action":{"op":"search","query":"folded words"}}`
sends just the query to an isolated Sol search worker. Use Ctrl-D to finish.

## Search and visit

A decision starts with a thought and can end with one action. To follow
a link or return to a remembered page, choose an integer ID from the
current state's `destinations`. For example, if the state includes

```json
{"destinations":[{"id":1,"label":"More words","url":"https://example.org/words"},{"id":2,"url":"https://example.org/folds"}]}
```

then the following decision selects the second destination.

```json
{"thought":"I want to read that part about folds again.","action":{"op":"visit","id":2}}
```

IDs start at 1 and apply only to this decision. The simulator lists current
links in page order, then recent result URLs from newest to oldest, then
recalled sources in recall order. Each URL gets one ID. The current URL
is omitted from the added sources. A visit requires a current destination.
Reading within the document is also possible without any links.
An invalid decision stops manual input before saving that step.

A visit to a recent or recalled URL restores the latest successful observation
for that URL, including its links, without a request. A link alone or a URL
with only failed attempts requires a fetch. Use `search` for fresh results
even if the query appeared earlier. A cached visit still updates memory and
mood. A quiet thought leaves the page in place without reading it again.

If a destination failed earlier in the same trajectory, its entry includes
the number of failed attempts since the last success and the latest error.

```json
{"id":1,"label":"More words","url":"https://example.org/words","failure_count":2,"last_error":"HTTP 403"}
```

This warning stays with the exact URL originally selected, even after a
redirect or a change of destination ID. It survives quiet steps, page
changes, resume and branching. It appears only when the URL would already
be available. A retry is still allowed. Success clears the warning.
Separate trajectories keep independent records. The offline filter's
identical-error rule is unchanged.

### Progressive reading

A document exposes `page.passage` and `page.passages` (one-based
position and total). Search result lists and old snapshot pages have
neither field. On an indexed document, a thought can end with either
of these actions.

```json
{"thought":"What happened next?","action":{"op":"scroll","direction":"down"}}
{"thought":"Where did I see that name?","action":{"op":"find","text":"Icarus"}}
```

Use `up` to read the previous passage. Scrolling beyond either end is
invalid. Find matches literal text without regard to case or differences
in whitespace. It starts at the next passage and wraps once. A miss
leaves the current passage and menu intact and adds no URL warning.
The report counts scrolls, finds and misses separately from page returns
and failed fetches.

Passages target 320–448 Olmicro tokens with roughly 24 tokens of overlap.
The reader prefers paragraph, sentence and word boundaries. Short pages
fit in one view. Current links and headings elsewhere in the document
share up to 30 numbered destinations. Select a heading with `visit(id)`.
Pages without headings support the same scrolling and text search.

The private trace stores the cleaned document and passage boundaries
once per fetch. Local navigation, replay and cached returns reuse them
without another fetch. Only the selected passage goes to the memory
encoder. Unread body text and links stay out of the model transcript.
The snapshot browser loads the pinned Olmicro tokenizer on its first
document visit. Continuous runs reuse the training tokenizer.

### Live search and page reads

The worker must issue one native live search with the exact query. The
adapter reads the completed tool event from the CLI JSON stream, ignores
the worker’s final message and saves the raw results under
`searches/<step>.json`. One sees the original titles and snippets in tool
order with numbered, distinct HTTPS links, up to 4,000 characters and
30 links. The reserved `https://search.invalid/?q=…` address identifies
a search in the trace. Visiting saved results preserves their original order.

Opening a page uses BrowserGym openended with an offline, temporary Chromium
context. A separate HTTPS reader sends credential-free GET requests to
public addresses, checking redirects individually. The browser receives
escaped text and links. The reader accepts HTML and plain text up to 2 MB
and exposes one passage at a time. Scripts, forms,
downloads, media and arbitrary browser commands are unavailable. Some sites
require scripts or block automated searches. Links to named sections move
the reading window to the target when present.

Ordinary page failures produce an observation and leave the prior page and
history intact. A missing, extra or rewritten tool call, malformed
response or worker outage leaves the last saved trace intact. Resume to
generate a fresh decision from that state. Public sites can log visits.

## Inspect and replay

`trace.json` is an observer-only snapshot, atomically replaced after each
decision. It contains the settings, seed, graph, history indices and event
log. Node indices are stable. Each node records links to earlier nodes only,
and activation travels in both directions. Events record the decision,
any new result, changed memory indices, possible conflicts, activation,
recall and mood. A quiet decision keeps the current page without learning
it again. Resuming requires no network replay.

New traces use version 3. Replay reconstructs the original inputs for
version 1 and 2 archives without adding warnings to historical decisions.
Use `--from-trace` with a fresh output directory to continue either version.
Version 2 also supports `--resume`. The simulator rebuilds failure counts
from the saved prefix offline and shows them from the first new decision.
Set `--first` to that step when filtering the branch for training.

Only pass `Trace.visible()` to the decision maker. The fixed prompt is
available via `experiments.one.run.instructions()`. The profile and
[settings](../../characters/one/settings.json) live separately from Zero's
fixed-graph dialogue simulator. The thresholds are initial heuristics.
Negation and quantity changes can flag potential conflicts between similar
texts. They cannot establish which claim is true. The strongest active
conflict gets a recall slot. Remaining slots are sampled without replacement
by activation, deterministically seeded per thought.

## Filter trajectories offline

Pass one or more saved traces directly to the local filter in a stable order.

```sh
python -m experiments.one.filter runs/one-first/trace.json --output runs/one-screen
```

Keep the default `--first 1` for spontaneous starts. Use `--first 2` for
a supplied opening or set it to the first new step for a branch. Filter
traces with different starting steps separately. Earlier steps provide
context and never count toward the candidate total.

The filter replays navigation, history, memory references, source growth
and recall without model calls, browsing or source edits. It excludes
malformed archives and records errors. It cannot check factual grounding
or character fidelity.

The first copy of each exact sequence of visible states, decisions and
results wins. The filter then queues four kinds of repetition.

* **Opening.** Flag the third use of any six consecutive words in the
  first generated thought of distinct traces in this batch. Count each
  phrase once per trace. For shorter openings compare the entire word
  sequence. Ignore punctuation between words and treat curly and straight
  apostrophes alike. Set `--opening-limit N` to allow N uses.
* **Thought.** Flag an exact repeat anywhere in the same trajectory.
* **Search.** Flag the same query within the previous four decisions or
  on its third and later uses anywhere in the trajectory. Quiet steps and
  visits count toward elapsed decisions. A cached visit to search results
  never adds another query.
* **Failed read.** Flag the fourth and later identical errors at the same
  URL. Success or a different error at that URL resets the streak. Visits
  elsewhere leave it alone.

Thoughts and queries use Unicode, case and whitespace normalization.
Supplied context counts toward repetition within a trajectory. The
[calibration results](#filter-calibration) describe the tradeoffs.

* `summary.json` records thresholds, sources, counts, overused phrases,
  duplicate and error details, and the status, reasons and ID for each
  unique trajectory's generated steps.
* `queue.jsonl` gives the pre-decision state, decision and reasons for
  each unresolved flag. A flag holds that step and its entire suffix, so
  the held count can exceed the queue length.
* `trace-NNN/trace.json` saves the exact checkpoint before the first hold
  or rejection, including any supplied context. Only prefixes containing
  at least one candidate decision are written. Use them with `--from-trace`.

To resolve flags, save a JSON object mapping decision IDs from the queue
or summary to `"keep"` or `"reject"`. Rerun the same inputs with
`--verdicts verdicts.json` and a fresh `--output`. A keep clears only its
own flag. A rejection discards that decision and everything after it.
Omit undecided IDs. Unknown IDs or verdicts from changed traces, first
steps or reasons stop publication. Carry previous verdicts
forward when adding new ones.

### Filter calibration

Compared with `f0b2440` on version 1 archives, before any manual verdicts.
Counts are generated decisions in resumable prefixes. A single opening
flag can hold a whole trace. Queue counts include later flags in held
suffixes.

| Sol batch | Generated | Previous candidates | New candidates | Previous queue | New queue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four 20-step batches, 200 traces | 3,800 | 3,113 | 3,684 | 38 | 7 |
| B, 50 steps, 50 traces | 2,470 | 2,074 | 2,378 | 11 | 19 |
| Remaining B, 20 steps, 20 traces | 380 | 361 | 380 | 1 | 0 |
| Total | 6,650 | 5,548 | 6,442 | 50 | 26 |

For reproduction, screen `runs/one-sol-sol`, `runs/one-abc/A`,
`runs/one-abc/C` and `runs/one-seed-pilot` separately in sorted
candidate/run order with `--first 2`. For `runs/one-b-50`, use plan order
and separate the 20 spontaneous starts (`--first 1`) from the 30 supplied
starts (`--first 2`). Exclude their original 20-step sources when screening
the remaining `runs/one-abc/B` traces. Batch boundaries and ordering matter.

* The old three-word prefix held unrelated starts such as “I wonder what”.
  On the first 200 traces, five-, six- and seven-word spans flagged 11,
  six and four openings respectively. Six caught “first sentence will
  make me picture” even with an extra word earlier in the thought. Five
  also matched “I wonder what someone else”. Paraphrases can still pass.
* Counting the last four searches caught returns as far apart as 39
  decisions. Four decisions matches the default recent context. Windows
  of two through eight gave identical counts here. Immediate loops are
  covered by tests, with little evidence for the exact cutoff in these runs.
* Run 44 in the 50-step batch tried the same unsupported file ten times.
  Starting review on failure three, four or five held 195, 92 or 51
  decisions respectively across that batch with other rules fixed.
  Four allows two retries and still catches all five traces with four
  or more matching failures. Those five traces accounted for all 19
  queue entries, including one repeated query. All 50 retained a prefix.

These figures measure retention and review load. The 50-step runs informed
the retry rule. The remaining 20 B runs share seed families and had no new
flags. A separate 50-trace Inkling check retained all nine exact thought
flags. None of these comparisons establish semantic quality or performance
on fresh version 2 generation.

## Tests

Run `python -m unittest discover -s tests -p 'test_one*.py'` for the offline
checks. Set `ONE_BROWSER_TEST=1` to include the real Chromium test using
fixture pages. Generation tests use simulated model responses.
