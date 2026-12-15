# Create a character

Copy `characters/zero/` into a new directory under `characters/`. The directory
name becomes the value for `--character`. You can also pass an external path.

1. Change the name and pronouns in `character.json`. Remove the dataset field
   unless you have a matching Hugging Face dataset. Use `train --data FILE`
   to supply a local JSONL file.
2. Replace `core.md`, `style.md` and `graph.json`. Nodes need unique IDs,
   labels, descriptions, valence and arousal in [−1, 1]. Every node needs a
   neighbour. List each undirected edge once.
3. Edit `prompt.md` to control how the simulator combines those files with
   the current mood, energy, associations and target length. Keep the template
   placeholders you need. Double any literal braces.
4. Tune `simulation.json`. Length ranges and weights must align. Set
   `settings.initial_nodes` no higher than the number of nodes. The CLI
   config override takes just the fields inside `settings`.
5. Review all the patterns and cutoffs in `filters.json`. Surface replacements
   affect validation only. The original wording goes into training data.
6. Replace `control.md` and the files under `evaluation/`. The control is
   the static baseline prompt. The judge uses the rubric with `{facts}` and
   `{control}` inserted. Keep the score keys and types in the rubric consistent
   with [judge.py](../dramatist/evaluation/judge.py).

Preview locally before making teacher calls. For a directory named `mira`, run

```sh
dramatist simulate --character mira --keywords-only --json "Hello"
dramatist generate --character mira --plan-only --output runs/mira-preview
dramatist evaluate --character mira --plan-only --output runs/mira-eval
```

Use `--personas FILE` for offline plans. Each line must contain a JSON object
with a nonempty `persona` string. Choose a fresh output directory if you
change profiles. Keep external profiles at their recorded paths for replay.
