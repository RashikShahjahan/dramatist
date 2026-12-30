# Create a character

Put a directory under `characters/` or pass its path to `--character`. Three
files are required for generation, filtering and training with local data.

| File | Contents |
| --- | --- |
| [Zero's core.md](../characters/zero/core.md) | Identity, background, motivations, knowledge and limits |
| [Zero's style.md](../characters/zero/style.md) | How the character speaks or acts |
| [Zero's graph.json](../characters/zero/graph.json) | Memories, emotional associations and links between them |

In Zero's graph, the `box` node describes the white plastic capsule.
Give each node a unique string `id`, a `label`, a `description` and numeric
`valence` and `arousal` in [−1, 1]. Every node needs a neighbour. List each
undirected edge once. The default activates up to three nodes initially.

Preview the graph, mood and teacher prompt locally. This command doesn't
invoke the agent, environment or teacher.

```sh
dramatist simulate --character zero --keywords-only "What is the box made of?"
```

## Choose a Partner

Zero uses the [default persona](../partners/default/README.md).
The persona teacher generates its own goal and responds to the character.
Use `--personas FILE` for a local JSONL file with a nonempty `persona` string
in each row. Otherwise, planning can download PersonaHub.

To preview a conversation offline, give Zero a local persona. Planning
validates the graph and records the persona, teachers and seeds.

```sh
mkdir -p runs
echo '{"persona":"A photographer curious about the box."}' > runs/zero-persona.jsonl
dramatist generate --character zero --personas runs/zero-persona.jsonl \
  --keywords-only --output runs/zero-preview --plan-only
```

Inspect `runs/zero-preview/plan.json`. **Only run trusted profiles.** Generation
imports character and environment Python with the permissions of your user.
Planning, filtering and training do not import that profile code.

To start billable generation, set `OPENROUTER_API_KEY` and repeat the command
with `--resume` in place of `--plan-only`. A tool-using agent can make several
teacher requests per turn. Choose a teacher that supports its tools and output
schema. For a local OpenAI-compatible endpoint use `--character-url` including
`/v1` and optionally `CHARACTER_API_KEY`. Keep the same settings when resuming.

Once generation finishes, Zero's [filter](filtering.md) makes paid OpenRouter
requests for uncached marker checks.

```sh
dramatist filter runs/zero-preview
```

Review `runs/zero-preview/filtered/review.html`. The [training pipeline](training.md)
accepts `--character zero --data runs/zero-preview/filtered/train.jsonl`.

## Add a Pydantic AI harness

Zero runs without a harness. Dramatist sends the current graph prompt and
public history directly to the teacher. To try a tool on a copy of Zero,
define `create_agent()` in the copy's `harness.py`
or `harness/__init__.py`. Dramatist calls it once per episode and supplies
the planned model, character prompt and current observation at run time.

```python
from pydantic_ai import Agent, RunContext
from dramatist.simulation.harness import CharacterContext


def recall(ctx: RunContext[CharacterContext]) -> list[str]:
    """Return the IDs of memories that came to mind this turn."""
    return ctx.deps.turn.rendered


def create_agent():
    return Agent(deps_type=CharacterContext, tools=[recall])
```

Tools can inspect `ctx.deps.turn` and store private JSON data in
`ctx.deps.state`. Store anything needed after a restart there. Each agent run
sees the public history, the new input and the current prompt. Prior tool
messages and earlier system prompts stay out of the next turn.

A string result becomes the assistant reply. A structured result becomes
JSON text. Include every action the student should learn in that result.
Expose changing facts the deployed student needs in the observation. Private
tool data and teacher instructions are unavailable to the student.

## Add an environment

An environment supplies observations directly. Use `--partner-profile` to
select it, or set `partner` in `character.json` for a default. The CLI takes
precedence. For example, to ask Zero about the box and react to his answer,
create a directory under `partners/` with this `partner.json`.

```json
{
  "type": "environment",
  "max_turns": 2,
  "scenarios": [{"question": "What is the box made of?", "keyword": "plastic"}]
}
```

Add `environment.py` or `environment/__init__.py` in that directory.

```python
async def observe(*, scenario, seed, state, action):
    if action is None:
        return scenario["question"]
    if state.get("followed_up") or scenario["keyword"] in action.casefold():
        return None
    state["followed_up"] = True
    return "What does the surface feel like?"
```

The first call gets an empty state and `action=None`. Return a nonempty
string or JSON observation. Subsequent calls receive the character's public
output as text. Parse JSON actions with `json.loads(action)`. Return `None`
to end the episode after at least one response. The environment receives
the last action even at the turn limit. Each episode has a separate seed,
scenario and mutable JSON state.

Dramatist saves each observation before calling the teacher. A successful
reply commits graph and agent state together. A restart can repeat an
unfinished agent run or environment callback. Keep tools read-only or make
external effects safe to retry. Use the episode seed and turn index to
identify repeated operations. Profile source hashes are checked on resume.

## Optional files

- `prompt.md` overrides the default teacher template. Available fields are
  `{core}`, `{style}`, `{mood}`, `{energy}`, `{associations}`, `{target}` and
  `{unit}`. Escape literal braces by doubling them. The default template
  leaves response length to the character.
- `simulation.json` overrides [simulation defaults](../configs/generation/simulation.json).
  Its `settings` object can override graph dynamics. The CLI override
  `--character-config` takes just that inner object.
- `filters.json` overrides [local checks](../configs/generation/filters.json).
  Set `marker_model` and supply `markers.md` with the K/A/B label mapping
  to enable [paid marker checks](filtering.md).
- `character.json` can also specify the display `name` and a Hub `dataset`
  for training without `--data`.
- The existing conversational [evaluation](evaluation.md) command additionally
  uses pronouns, `control.md` and the files in `evaluation/`. It does not run
  environment episodes.
