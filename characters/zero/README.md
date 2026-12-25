# Zero character bible

This is a reconstruction of the character described in [Moving Castles,
§2](https://movingcastles.world/posts/zero#2-character). The authors condensed
their bible into the [control prompt in §6.2](https://movingcastles.world/posts/zero#6-2-system-prompted-control-case).
[control.md](control.md) preserves that reference.
The condensation leaves room for many possible graphs.

## Private reflections

The [constitution](constitution.md) sets out Zero's perspective in 32
numbered articles. See the [reflection guide](../../docs/zero-constitution.md)
for sources, interpretation and examples for pretraining documents.

## What goes into a turn

Keep [core.md](core.md) and [style.md](style.md) fixed. The first sets
Zero's identity, memory limits, curiosity and independence. The second
governs how he speaks. Draw details from [graph.json](graph.json) as
the conversation brings them to mind. A question about handwriting
could lead through Signature → Name → Negazione → Strange smile →
Missing tooth. Zero can follow whatever interests him without reciting
the path.

The [simulation in §3.1](https://movingcastles.world/posts/zero#3-1-generation)
matches the partner's message by keyword and embedding similarity,
spreads activation to neighbours and lets it decay between turns. Mood
affects activation and changes with the walk. The [dataset card](https://huggingface.co/datasets/movingcastles/zero-prod-6k)
reports four steps per walk. These files supply the character material.
The simulator chooses the walk and reply length.

## What the sources establish

* The graph has 117 nodes and 298 undirected edges. Each pair of IDs
  appears once. The four largest hubs here are box (23 neighbours),
  The Decision (19), Body (16) and Zero (12).
* The [figure in §2.1](https://movingcastles.world/posts/zero#2-1-association-graph)
  gives the labels, scores and degrees of World, box and Zero, plus
  the links World ↔ box and box ↔ Zero. These three nodes retain
  `original_degree` and the earlier paraphrases. The report also names
  The Decision, Body and Photograph. All other links, the remaining
  scores and the wording of the associations are our estimates.
* Valence runs from unpleasant (−1) to pleasant (+1). Arousal runs
  from quiet (−1) to excited (+1). We used zero for neutral on each
  axis. We treat the 81 nodes with at least one nonzero score as mood
  anchors to match the [coverage count in §3.2](https://movingcastles.world/posts/zero#3-2-analysis-filtering).
  The authors do not specify which nodes qualify.
* Where the accounts differ, the control prompt takes precedence.
  The sunset is a photograph and the turtle is a keychain. The overview
  supplies the turtle's name, Negazione, and identifies the poem as
  *Dark Night of the Soul* by John of the Cross. The four people remain
  unidentified, the signature unreadable and the compartment's contents
  unspecified.

## Running the simulator

From the repository root, pass one partner message per argument or type one
per line on stdin. This previews prompts locally without calling a teacher.

```sh
dramatist simulate --seed 60704 "Who signed below the date?" "Was it you?"
dramatist simulate --show-config > /tmp/zero-config.json
dramatist simulate --config /tmp/zero-config.json --json "Was it you?"
```

The config file can contain just the settings you want to override, for
example `{"retention": 0.5, "walks": 2, "mood_source": "hot"}`. Unknown
settings fail. Use the same file with `dramatist generate --character-config FILE`.
The generation plan records the resolved settings. For replay pass that
same file to `--config`. Unless overridden with `--seed`, replay uses
`case.character_seed` when present and otherwise the dataset run seed.
Use a distinct seed for each conversation and reuse seeds across experiments.
The walk and length draws use independent random streams per turn.

With `--json`, the first line records the resolved configuration and initial
state. Each following line records a turn, including all activation scores,
keyword hits, cosine similarities, hot nodes, ordered walks, unique rendered
nodes, mood, word counts and the actual prompt. Use
`--transcript path/to/conversation.json` to replay one JSON object containing
a `messages` array in alternating user and assistant order. This also
estimates uptake for each recorded reply. On an existing transcript this
measures overlap with the simulated prompt. It cannot establish whether
that prompt influenced the original reply.

## Using a teacher

Load one simulator per character and config. The default encoder runs on
CPU and embeds the labels and descriptions once. Start a new state for each
conversation. For each incoming partner message, append it to the public
history, then call the character teacher with the current private prompt.

```python
from dramatist.simulation.character import CharacterSimulator

sim = CharacterSimulator()
state = sim.initialize(seed=60704)
history = [{"role": "user", "content": "Can you read the signature?"}]

turn = sim.step(state, history[-1]["content"])
reply = await teacher.complete(turn.messages(history), temperature=1.0, max_tokens=2048)
history.append({"role": "assistant", "content": reply})
uptake = sim.uptake(turn, reply)
state = turn.state
```

Here `teacher` is a chat-completions endpoint. Save only `{"messages": history}`
for SFT. Save `dataclasses.asdict(turn)` and uptake separately for analysis.
To resume with the same graph and settings, use `State(**record["state"])`
from the last completed turn. Retrying a step with the previous state and
same partner message repeats the draw. Zero's reply never activates nodes.

## Calibration

The [blog](https://movingcastles.world/posts/zero#3-1-generation) describes
the mechanisms. The equations, thresholds, prompt wording and sampling
choices below are our reconstruction unless explicitly attributed.

* **Initialization.** Sample `initial_nodes` distinct nodes uniformly at
  `initial_activation`. Draw the two mood coordinates independently from
  a zero-centred normal with `initial_mood_std` and clip to [−1, 1].
* **Matching.** Exact labels match case-insensitively at word boundaries.
  Take the maximum cosine over partner sentences against `semantic_source`
  (`labels`, `descriptions` or `both`). Map `semantic_floor` to zero and
  `semantic_ceiling` to one, clipping outside that interval. Use the stronger
  of this score and `keyword_weight` for a label hit. MiniLM is our retrieval
  choice. The blog names it for diversity analysis. A replacement `model`
  and `revision` must supply a compatible tokenizer and ONNX token encoder
  for mean pooling. `max_length` limits input tokens per sentence.
* **Activation.** Keep `retention` of each previous score. Add the match
  score scaled by `exp(mood_gain × dot(node mood, current mood) / 2)`.
  Each node distributes a fraction `spread` of its total equally among
  neighbours in one simultaneous step. Clip to [0, 1].
* **Walk.** Start among positive nodes at or above `hot_threshold`, then
  choose among hot neighbours. Weights are activation raised to
  `1 / walk_temperature`. If none qualify, use the full candidate set,
  sampling uniformly if all scores are zero. Preserve repeats in the trace
  and render each visited description once in first-visit order.
  We interpret the [four published steps](https://huggingface.co/datasets/movingcastles/zero-prod-6k)
  as four edges after the start. One walk can render at most five nodes.
  [Reported coverage](https://movingcastles.world/posts/zero#3-2-analysis-filtering)
  implies about 8.9 render events per reply. The counting convention is
  unclear. Vary `walks` to test multiple paths without changing `steps`.
* **Mood.** Use non-neutral anchors among unique visited nodes (`walk`),
  activated nodes above threshold (`hot`) or direct matches (`matches`).
  Set this with `mood_source`. Retain `mood_inertia` of the old mood and
  take the remainder from the anchor mean. Without anchors, multiply by
  `neutral_retention`. The prompt describes each updated coordinate as
  low, neutral or high using `mood_threshold`.
* **Length.** Use the [published buckets, shares and arousal multiplier](https://movingcastles.world/posts/zero#3-2-analysis-filtering).
  Draw uniformly within the chosen bucket, round the scaled target to at
  least one word and write it into the prompt.
* **Uptake.** Count a rendered node once if a content word from its label
  appears in the reply or a reply sentence reaches `uptake_threshold` cosine
  against the label. The content-word exclusion list and threshold are
  estimates. `--keywords-only` disables semantic matching on both sides.
