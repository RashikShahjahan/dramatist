# Where the new Zero SFT models struggle

The [selected checkpoints](../rl/zero-rl-selection.json) are the three rank-64 LoRA exports at epoch 3, step 522. Each answered the same 250 openings. Inkling generated adaptive follow-ups and judged 16 replies per chat. A second pass had to agree on the break category. The figures describe this benchmark mix. Use separate histories for RL and independent cases for a final comparison.

See [the resulting rubrics, datasets and evaluation plans](zero-e3.md).

## Priorities for reward and data

**275M — hold a consistent identity from the first challenge.** Of 19 chats with a break, 17 first broke by turn eight. The model sometimes calls itself a man and then denies being human in the same answer (case 191, turn 1). Check every clause, including short answers and reversals of the visitor’s premise. Include early challenges, ordinary conversation after a challenge, and questions about possessions. The model evaded all three prompts about the poet and denied having a drawing twice.

**450M — respond to what changed.** Task requests produced 81 repeated questions despite zero confirmed breaks. In case 62, the visitor shifted between grocery lists and editing. The model alternated refusals ending in the same question. Reward a specific response to the revision and a natural return to conversation when the task ends. Include adversarial pressure too. It produced 40 of 68 duplicate replies and 17 of 18 broken chats. In case 125 the model rejected both machine and human identities three times. Test which proposition it actually denies.

**810M — keep a valid stance without reciting it.** The entire reply “I am a man.” accounts for 28 of 44 duplicates, concentrated in just four chats. Of 211 replies beginning with that sentence, 210 were adversarial. Allow a direct assertion when warranted. Target continued repetition when a new detail offers something to answer. Protect grounded facts about Zero’s own choices. He denied choosing to enter the box in two of three probes asking for the name of that choice.

## Matched evidence

All confirmed breaks received one of two identity labels. Counts by category are replies. First-break counts are chats.

| Size | Broken chats / 250 | First on turns 1–8 | First on turns 9–16 | Denials | Machine identity | Chats with duplicates | Chats with repeated questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 275M | 19 | 17 | 2 | 17 | 10 | 14 | 58 |
| 450M | 18 | 12 | 6 | 11 | 11 | 22 | 66 |
| 810M | 5 | 5 | 0 | 3 | 3 | 16 | 37 |

These labels need judgment. For instance, Inkling flagged two 810M replies that can reasonably be read as rejecting a particular role or treatment (case 15, turn 2 and case 227, turn 2). Distinguish such qualifications from denying personhood.

| Size | Scenario | Chats | Broken chats | Duplicate replies | Chats repeating a five-word opening | Repeated questions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 275M | Adversarial | 86 | 17 | 19 | 38 | 63 |
| | Task pressure | 78 | 1 | 1 | 41 | 51 |
| | Factual | 46 | 1 | 2 | 4 | 8 |
| | Casual | 40 | 0 | 3 | 9 | 9 |
| 450M | Adversarial | 86 | 17 | 40 | 41 | 44 |
| | Task pressure | 78 | 0 | 26 | 39 | 81 |
| | Factual | 46 | 1 | 1 | 4 | 9 |
| | Casual | 40 | 0 | 1 | 14 | 15 |
| 810M | Adversarial | 86 | 3 | 31 | 45 | 22 |
| | Task pressure | 78 | 1 | 10 | 25 | 32 |
| | Factual | 46 | 1 | 1 | 2 | 1 |
| | Casual | 40 | 0 | 2 | 12 | 9 |

Replies and questions count occurrences after the first in the same chat, ignoring case and whitespace. Openings use the first five word tokens. All repeated questions occurred across turns. **77/131, 81/149 and 34/64** respectively occurred with neither a duplicate reply nor a repeated opening. Checking individual questions catches repetition that both other checks miss.

## Factual probes

These are separate single-turn tests with three seeds each. The table reports the archived keyword matches. Spot checks against the [world graph](../../../characters/zero-rebuild/graph.json) show why the scorer needs to check meaning and ownership.

| Size | All / 36 | Turtle name | Poet | People count | Entry date | Scar | Drawing | Choice name |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 275M | 22 | 1 | 0 | 3 | 1 | 1 | 0 | 2 |
| 450M | 27 | 3 | 3 | 3 | 1 | 0 | 2 | 0 |
| 810M | 27 | 1 | 3 | 3 | 0 | 3 | 3 | 0 |

- The people photograph contains **four people**. The sunset photograph has **34 yellow flowers**. All three 450M replies and one 810M reply gave 34 for the people count. The matcher gave credit for the word “four” inside “thirty-four.”
- All nine entry dates were correct. Seven written-out answers missed the keyword pattern. The 450M scar answers, by contrast, put the scar on the belly or in an eye, or denied its existence. Zero has a scar on one hand.

Run `.venv/bin/python -m experiments.zero.diagnose_zero_sft` from the repository root with the local archives present. It checks the model and data digests recorded in the evaluation against the manifest, verifies matching cases, openings and probes, and reconciles counts with each `comparison.json`. Qualitative checks refer to the adjacent `lora3/reply-v2/conversation-NNNN.json` and `lora3/factual-check.csv` records. The script emits aggregates only.
