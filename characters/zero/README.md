# Zero character bible

This is a reconstruction of the character described in [Moving Castles,
§2](https://movingcastles.world/posts/zero#2-character). The authors condensed
their bible into the [control prompt in §6.2](https://movingcastles.world/posts/zero#6-2-system-prompted-control-case).
[FULL_SYSTEM_PROMPT.md](FULL_SYSTEM_PROMPT.md) preserves that reference.
The condensation leaves room for many possible graphs.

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
