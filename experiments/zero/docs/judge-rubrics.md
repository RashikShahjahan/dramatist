# Zero judge calibration

New Zero and Zero Rebuild RL runs default to the [four-call reward](../../../docs/reinforcement.md#four-independent-ratings).
It uses Qwen4-35B-A3B to score voice, world consistency, personality and
engagement independently. Each call returns one integer from 0 to 10.
The trainer uses their unrounded mean. This project experiment was inspired
by the four dimensions in Moving Castles. We chose the scoring format and
the exact rubric locally.

## Frozen judge

The [calibration lock](../../../configs/rl/axes/lock.json) pins the benchmarked
Zero Rebuild prompts for Voice 2, World 2, original personality and
Engagement 2. It records the source commit, model, decoding settings,
aggregation and hashes of the four rendered prompts. The original Zero
profile uses the same criteria with its own character reference.
The offline test in `tests/test_rewards.py` checks the outgoing requests
and unrounded mean. Existing plans retain their saved reward versions.
The lock checks local configuration. Provider updates can still change
the model's responses.

## Data and selection

The comparison covers saved replies from the repaired 275M SFT at epoch 1.
One AI reviewer assigned an overall fidelity grade from 0 to 3 and a
separate hard-break flag. Some long visitor messages were abbreviated
during labeling. The judge saw the full conversation up to the reply,
the candidate and the character reference. It saw no reference grades.
There are no separate human labels for individual axes.

We used 150 conversations for tuning and 50 for validation, with 16 turns
each. Another 50 conversations remained in reserve. Validation has been
used in multiple comparisons. Treat small differences as exploratory.
The temperature was zero with reasoning disabled and a 128-token output
limit. OpenRouter routed calls to several providers.

For each pair of axes we tried two revisions of each prompt. We kept the
other two axes fixed and compared all nine combinations, including the
originals, on 2,400 tuning turns. For each axis the better revision was the
one that gave the higher four-call Spearman correlation when substituted
alone. We then selected among those two individual changes, both changes
together and no changes. We broke ties by within-chat ordering and then
break F1. The break cutoff for each combination maximized tuning F1 with
ties going to the lower cutoff. This threshold is only for reporting.

## World consistency and engagement

The world rubric checks the coherence of the whole account before rewarding
any one correct detail. The engagement rubric gives credit for a pointed
refusal and penalizes drift after a topical opening. Using both revisions
raised validation Spearman from 0.550 to 0.568 and within-chat ordering
from 78.97% to 79.89%. Break F1 fell from 0.780 to 0.732. These two
revisions were fixed for the next experiment.

## Voice and personality

The second voice revision penalizes empty verbal loops and rewards natural
rhythm, concrete language and economy. A series of short sentences can
still ramble. The second personality revision distinguishes a coherent
stance from stock hostility and gives credit for quiet self-assurance.

### Tuning correlations on 2,400 replies

The table links each set of criteria. To reconstruct a trial prompt use
the relevant file's stripped contents as `criteria` in the
[shared template](../../../configs/rl/axes/template.md). The [renderer](../../../dramatist/rl/rewards.py)
inserts the axis name and the character profile.

| Voice | [Original personality](../../../configs/rl/axes/personality.md) | [Personality 1](axis-trials/personality_1.md) | [Personality 2](axis-trials/personality_2.md) |
|---|---:|---:|---:|
| [Original](axis-trials/voice_0.md) | .5670 | .5599 | .5676 |
| [Voice 1](axis-trials/voice_1.md) | .5825 | .5763 | .5822 |
| [Voice 2](../../../configs/rl/axes/voice.md) | **.5848** | .5771 | .5828 |

The highest tuning correlation came from Voice 2 with the original personality
criteria. This is the configuration used by `--reward-version mc-split`.

### Validation on 800 replies

| Change from the previous four-call judge | Spearman | Within-chat ordering | Ties | Break cutoff | Breaks caught / 18 | False alarms | Break F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neither | .5679 | 79.89% | 7.70% | ≤1.00 | 15 | 8 | .732 |
| Voice 2 | .5923 | 80.95% | 7.13% | ≤1.00 | 15 | 7 | .750 |
| Personality 2 | .5714 | 79.92% | 6.65% | ≤1.00 | 14 | 7 | .718 |
| Both | .5923 | 80.65% | 6.68% | ≤1.50 | 17 | 7 | .810 |

Voice 2 improved validation correlation by .0244 with a paired 95% interval
of +.0106 to +.0391. The ordering gain was 1.07 percentage points with an
interval of +0.04 to +2.16 points. We resampled 50 whole conversations
5,000 times. Ordering averages agreement per chat among pairs of differently
graded turns, scoring ties as half correct. The tie rate pools those pairs.

Adding Personality 2 to Voice 2 left overall correlation essentially unchanged.
Together they had the highest observed break F1. The higher break cutoff
helped recall. At a shared cutoff of 1.0 both detected 15 breaks, with five
false alarms for the pair versus seven for Voice 2 alone. The paired interval
for the pair's F1 change from the previous judge spans zero. Only 18 turns
were labeled as breaks. The alternative personality criteria are archived
here for comparison.

These measurements assess agreement with a single reviewer across different
turns. They do not measure preferences between alternative completions of one
prompt or improvements in a trained policy.
