# Zero character sources

This is a partial reconstruction of Moving Castles' Zero. The files here are
our drafts. The authors call their generation bible `zero/v2`.

| File | What we have |
| --- | --- |
| [core.md](core.md) | A working personality derived from the character overview and the prompted control |
| [style.md](style.md) | A working voice guide derived from the prompted control |
| [graph.json](graph.json) | Three nodes with published scores and two confirmed links, with descriptions paraphrased from the diagram |

The [report, sections 2 and 3](https://movingcastles.world/posts/zero)
describes 117 nodes and 298 undirected edges. The graph fragment records
each link once. `original_degree` counts all neighbors in the published
figure, including the ones whose identities we don't have. The figure
shows 7 additional neighbors for World, 21 for box and 11 for Zero.
The report also names The Decision, Body and Photograph. We still need
to model their associations and assign scores.

## World details for the next pass

The [prompted control in section 6.2](https://movingcastles.world/posts/zero)
condenses the character for an evaluation baseline. Use it as evidence
when extending the graph. Keep details out of the static prompt when
they should surface only in response to particular topics.

* The enclosure fits a seated person. There is a molded seat, padding,
  ventilation, light and a toilet. Lavender and eucalyptus are familiar smells.
* An opening faces an aisle of stacked enclosures. He has glimpsed eyes
  across the aisle. An unseen speaker sometimes wakes him.
* A dated sign bears a signature he cannot read. He has no mirror.
  He can inspect a scar on one hand and feel a gap in his teeth.
* Five possessions give the conversation concrete subjects. They are a
  four-person photograph, a flower scene, a turtle named Negazione,
  John of the Cross's poem *Dark Night of the Soul* and a crayon drawing
  of a clown.

The overview calls the flower scene a painting and the turtle a plush toy.
The control describes a photograph and a turtle keychain. Leave the medium
and toy type open for now. The sample dialogue in section 6.5 also
varies the inventory, so it is better evidence for voice than for props.

## Generation references

The [dataset card](https://huggingface.co/datasets/movingcastles/zero-prod-6k)
documents a four-step walk. This fragment is too small for a useful walk.
The [run configuration and analysis files](https://huggingface.co/datasets/movingcastles/zero-prod-6k/tree/main/provenance)
are gated. The [released model](https://huggingface.co/movingcastles/zero)
can serve as a behavioral reference.
