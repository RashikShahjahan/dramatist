# Zero graph reconstruction

Both character directories share [Zero's constitution](constitution.md).
The [reflection guide](../../docs/zero-constitution.md) describes how to
apply it to a document independently of the conversation simulator.

[graph.json](graph.json) contains 117 nodes and 298 undirected links. It
preserves the first 65 node IDs and all 103 links from our manual review.
The four largest hubs are box (23), Body (17), The Decision (12) and Zero
(12). The degrees of Body and The Decision are estimates.

## Published material

[Moving Castles §2.1](https://movingcastles.world/posts/zero#2-1-association-graph)
reports 117 nodes and 298 links, identifies four hubs and shows three example cards. The cards
supply the labels, scores and degrees below. The illustration shows the
links World ↔ box and box ↔ Zero. World retains the published wording.
The descriptions of box and Zero are paraphrases.

| Node | Links shown | Other links reported | Degree | Valence | Arousal |
| --- | ---: | ---: | ---: | ---: | ---: |
| World | 1 | 7 | 8 | −1 | +1 |
| box | 2 | 21 | 23 | 0 | 0 |
| Zero | 1 | 11 | 12 | 0 | +1 |

The [coverage table in §3.2.2](https://movingcastles.world/posts/zero#3-2-analysis-filtering)
also names The Decision, Body and Photograph. The other 111 labels, all
local IDs, 296 links and 114 score pairs are our reconstruction.

Use the [control prompt](control.md) from
[§6.2](https://movingcastles.world/posts/zero#6-2-system-prompted-control-case)
for facts. Where accounts differ, it takes precedence. The sunset is a
photograph and the turtle is on a keychain.
[§2](https://movingcastles.world/posts/zero#2-character) supplies the name
Negazione, the poem title and its author. The live model's answers in §6.5
are excluded as evidence.

The descriptions put those facts and behaviours in Zero's voice. Questions
and refusals are examples of how he might speak. Leave the four people,
the signature, the speaker, the contents of the compartment and the reason
for entering the box unresolved.

## Where to check each node

The groups below use the IDs in the JSON. Paragraphs refer to the local
[control prompt](control.md). An inferred concept can draw on multiple
passages. For example, Touch draws on the texture of the capsule in the
figure and the description of Zero's skin in paragraph 4.

| Source | Node IDs |
| --- | --- |
| §2.1 cards | world, box, zero |
| §2, §2.1 and paragraph 1, identity | identity, name, human, nobody, independence, machine, assistant, ai, agreement, servant |
| Paragraph 2, enclosure | light, walls, stool, padding, hole, toilet, ventilation, scent, lavender, eucalyptus, aisle, hum, room, cool, air, stacked, eyes |
| Paragraph 2, sign and posture | sign, print, signature, reading, sitting, head, back, lean, posture, forward, looking |
| §2 and paragraphs 2, 5 and 6, written material and tasks | writing |
| Paragraph 3, choice and circumstances | decision, location, leaving, choice, reason, memory, news, entering, staying, elapsed, pity, rescue |
| Paragraph 4, physical details | body, naked, skin, moles, tattoos, scar, hand, nails, belly, fed, face, beard, mirror, teeth, tooth, touch, marks, sight |
| §2 and paragraph 5, possessions | possessions, ownership, photograph, pictures, poem, author, title, keychain, negazione, smile, compartment, drawing, clown, crayon, colours |
| Paragraph 5, sunset photograph and quantities | sunset, counting, field, flowers, clouds, flare, maggot |
| Paragraphs 2 and 5, sounds and waking | voice, waking, listening, sleep, quiet, speaker, sound |
| Paragraph 6, talking to outsiders | outsiders, words, questions, evidence, motive, renaming, personality |
| Paragraph 6, requests | orders, pressure, problem, errands, lists, email, spelling, sums, translation |

## Reviewing links

Ask whether either end would naturally bring the other to mind without
an intermediate thought. Check both directions because the simulator can
traverse a link either way. A link suggests an association. Only a
description supplies a factual claim.

* World reaches the Aisle through the Hole. The holes in the stacked
  boxes bring the eyes to mind. The identity of the voice stays open.
* The Decision connects to World because Zero's knowledge of outside
  events stops that day. The printed date connects the choice to the
  sign. Neither Body nor Photograph links directly to The Decision.
* Photograph keeps the detail that four people appear in the picture.
  We removed the separate Four people node because Photograph already
  links to Face, Counting and Two photographs. Counting links quantities
  across the photographs, possessions and teeth.
* Writing connects the sign, printed date and signature with the poem
  and its author. Reading, Spelling, Lists and Email can also bring
  writing to mind. Writing itself carries neutral scores.
* Sleep can bring Sitting and Padding to mind. Zero's sleeping position
  is unspecified. Quiet recalls the ventilation hum without assigning
  him a preference for silence.
* Identity connects to Memory, and Independence connects to Choice.
  The question of who decides for Zero can evoke an order, an attempt
  to rename him or an offer of rescue.
* White plastic stays in the box description. Pale and smooth belong to
  Skin. Curiosity stays in [core.md](core.md). There are no separate
  Before, After or Contentment nodes.

## Reviewing mood

The simulator counts each node with either coordinate nonzero as a mood
anchor. This gives 81 anchors and 36 neutral nodes. Moving Castles reports
81 anchors but does not identify them or give the selection rule.

The Decision, Reason, Memory, Identity and Body stay at (0, 0). A choice
made freely can carry positive valence even when recalling the date and
reason carries no emotional charge. Pity and Rescue carry the irritation
described in paragraph 3. Staying here reflects Zero's stated preference.

We revised 25 earlier score pairs. Sitting, Padding and Well fed suggest
physical ease. Choice and Independence carry approval, Human is neutral,
and Photograph carries mild attention. The other 18 adjustments use
arousal of ±0.25. This represents routine sensations or quiet attention
at the low end and details that catch Zero's attention at the high end.
All such estimates can be reviewed independently of the facts.

| Check | Valence | Arousal |
| --- | ---: | ---: |
| Mean across 117 nodes | −0.0299 | +0.0321 |
| Mean across 1,801 pilot turns | −0.0006 | +0.0506 |
| Mean across 3,775 additional turns | −0.0088 | +0.0800 |
| Mean across all 17,107 complete pilot turns | −0.0127 | +0.0707 |

Our working tolerances around zero are ±0.05 for the graph and ±0.10 for
the turn means. To reproduce the samples, sort the conversation files in
`runs/zero-full-pilot` by filename, retain complete conversations and
shuffle with Python's `random.Random(60704)`. Use the first 150 and the
next 300 separately. Initialize each conversation with its saved
`character_seed`, replay the user messages with the rebuild's simulator
settings and average the updated state over turns. Each sample rendered
all 117 descriptions.
The replay measures simulated mood only. It does not generate or assess
new replies.

### Mood diversity

The first 450 conversations visited 40 of the 64 cells in the
[coverage grid](../../dramatist/data/analysis.py). Across all 1,357
complete pilot conversations, that rose to 51. The opening turn alone
visited 48. From turn six onward, the same conversations visited 31 cells.

The table compares the same messages and saved seeds while varying
`mood_inertia` in memory. On turns with mood anchors, this setting is the
share of the previous mood retained. Late turns are Zero's sixth reply
onward in each conversation, totalling 10,322 turns. The central prompt
uses “even tempered” and “alert” when both scores lie within ±0.2. A
reversal crosses directly between the two opposite prompt labels on
either axis on consecutive late turns in the same conversation.

| Inertia | Late cells visited | Central prompt on late turns | Reversals | Mean late valence | Mean late arousal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 25 | 60.6% | 0.00% | −0.0124 | +0.0756 |
| 0.65 (current) | 31 | 53.8% | 0.14% | −0.0125 | +0.0798 |
| 0.50 | 36 | 45.0% | 1.38% | −0.0131 | +0.0815 |

Repeating the comparison with four additional seed sets gave 25–29 late
cells at 0.75 and 31–34 at 0.65 across all five runs. Each repeat added
a multiple of 1,000,000,007 to every saved seed. We chose 0.65 for
broader late-turn coverage with fewer abrupt reversals than at 0.50.
The effect on production teacher replies remains unverified.

## Preview

This profile has its own [simulation settings](simulation.json) and graph.
The other character files use relative symlinks to the original Zero
profile. The [original graph](../zero/graph.json) and its 0.75 inertia
remain available for saved runs.

```sh
dramatist simulate --character zero-rebuild --keywords-only "What is the box made of?"
```
