# Optimizing Zero’s Inkling writer

The experiment follows the [SPP generator selection workflow](https://github.com/epfl-dlab/spp-data/blob/main/docs/05-generator-selection.md).
Codex edits the prompt between rounds. A separate judge scores responses
with the [fixed rubric](../characters/zero/reflection-judge.md). The Python
runner handles sampling, anonymization, validation, selection and reporting.
It does not invoke an agent service or require Claude credentials.

## First Inkling trial

The pilot used the local TinyStories V2 training extract and a frozen
GPT-6.3 Astra rubric without human calibration. Seven revisions were tested
in four blind review batches including the baseline. They varied examples,
prompt length, attention to detail, citation position and everyday response
length. The winning [revision 7](../characters/zero/reflection-writer-inkling-v7.md)
scored 38/100 on development. The baseline scored 10/100.

Three fresh GPT-6.3 Astra sessions each judged a disjoint subset of held-out
stories. The same judge saw both anonymous versions of a given passage.

| First drafts | Baseline | Revision 7 |
| --- | ---: | ---: |
| Valid format and citations | 377/500 | 474/500 |
| Passed all checks | 122/500 | 210/500 |
| Passed on ordinary passages | 101/420 | 194/420 |
| Passed on relevant passages | 21/80 | 16/80 |
| Accepted relevant drafts with citations | 19 | 6 |

Revision 7 asks for a single personal reaction and demonstrates tagged
and untagged JSON separately. The improvement came from ordinary passages.
Among accepted drafts, 52/210 used “sounds like”, up from 12/122. Watch
for repeated phrasing and missed principles. The ordinary-only option was
chosen after seeing these results. It needs a fresh test before treating
its estimated performance as confirmed. Production uses Inkling self-review
with retries, so production yields will differ.

## Dedicated relevant-passage results

The second trial screened 9,468 fresh prefixes from the next 12 MiB of the
TinyStories V2 training file. Inkling suggested articles for 762. We drew
100 development passages and 500 held-out passages without replacement.
None shared an opening with either prior batch manifest after normalizing
case and whitespace. The original writer and nine revisions were scored
in five development rounds using the same rubric as the first trial.
The [R3 writer](../characters/zero/reflection-writer-inkling-r3.md) won
development. It repeats the suggested article's reading question at the
end of the prompt and puts matching tags first in all three fields.

Three new GPT-6.3 Astra sessions reviewed separate held-out packets with
writer names and suggestions hidden. They scored each valid first draft
once. There was no human calibration. All 500 passages count toward the
first three rates, including drafts rejected before judging.

| Held-out first drafts | Original | R3 |
| --- | ---: | ---: |
| Accepted | 79/500 | 73/500 |
| Strongly grounded citations | 95/500 | 110/500 |
| Both | 70/500 | 71/500 |
| Joint score | 17.25 | 17.55 |
| Valid for review | 429 | 461 |
| Missing central citation | 15 | 2 |
| Wrong or unsupported citation | 129 | 153 |
| Superficial or incomplete link | 170 | 197 |

R3 gained 50 and lost 49 passages on the combined requirement. It
matched the classifier’s exact article list on 448 of 461 reviewed drafts.
Among passages suggested for article 4.3 first, the combined count went
from 8 to 18 of 121. For article 2.4 it fell from 12 to 2 of 67.
These subgroup observations are exploratory. A spot check found that
the judge accepted a draft questioning whether farm animals were miserable
even though the passage explicitly said they were.

Keep the original relevant writer. For a reproduction with separate
writers, pass `--writer characters/zero/reflection-writer-inkling-r3.md`
and `--ordinary-writer characters/zero/reflection-writer-inkling-v7.md`
on a new generation plan. The dedicated evaluation covered R3 only on
classifier-positive stories.

## Run a trial on relevant passages

Use `--relevant-only` during preparation. The runner discards duplicate
prefixes and any previous openings supplied via `--exclude`. It samples
only classifier-positive documents and stops if there are too few.
Use a fresh extract of complete stories for this step. The example assumes
the two earlier batch manifests are available.

```sh
out=runs/inkling-relevant
python -m experiments.zero.optimize_inkling --output "$out" prepare \
  --source /path/to/fresh-extract.txt --seed 78125 --pool 9500 --skip 0 \
  --relevant-only --exclude runs/zero-inkling-opt-v1/batches.jsonl \
  --exclude runs/zero-spp-zero-10/batches.jsonl
```

Use the same run, pack, score, lock and report steps below. A writer may
include `{{reading_cues}}` to repeat the suggested questions from Zero's
annotation guidelines next to the task. This inserts only questions
associated with the input's suggested IDs. The judge never sees this hint.

In this mode only, append a diagnostic to each score line, for example
`0000 44344334 S`. After scoring, record the main issue with the link to
the constitution. Use `M` for a missing central citation, `W` for a wrong
or unsupported one, `S` for a superficial or incomplete link and `-` for
none of these. These labels aid inspection and do not change scores.

The selection metric is the harmonic mean of two percentages, both over
all first attempts. One is the normal acceptance rate. The other counts
drafts with at least one valid citation and grounding scores of 4 or 5
in both voices. The first tiebreaker is the number meeting both criteria,
followed by the standard rules. A high grounding score on an ordinary
reaction without citations can still count toward acceptance. Counting
it toward the second metric would reward the writer for avoiding the task.

## Run a comparison

Use an empty output folder and a TinyStories V2 training extract with at least
1,200 distinct stories. Only `prepare` and `run` use Tinker. Both use the
free Inkling endpoint and resume from completed checkpoints. The default
seed and skip reserve the original 100-story pilot. The classifier samples
600 stories from the next 1,100, retaining as many relevant cases as possible
up to half. The runner partitions them into 100 development and 500 test
cases, keeping similar proportions of classifier labels. Adjust `--skip`,
`--pool`, `--dev` and `--test` for a fresh experiment.

```sh
out=runs/inkling-trial
python -m experiments.zero.optimize_inkling --output "$out" prepare --source /path/to/TinyStoriesV2-GPT4-train.txt
cp characters/zero/reflection-writer-inkling-v7.md "$out/v7.md"
python -m experiments.zero.optimize_inkling --output "$out" run dev baseline v7
python -m experiments.zero.optimize_inkling --output "$out" pack dev round1 baseline v7
```

Each writer gets identical seeds, visible prefixes and classifier suggestions.
Only first attempts count. Malformed and duplicate drafts count as rejections.
The runner shuffles the anonymous pairs within each passage and submits
identical pairs once. An external judge reads only `judge.md` and the numbered
JSONL packets in `review/round1/`. Keep the mapping in `index.json` private.

For each candidate, score relevance, specificity, grounding and voice in
that order, first for the thought and then for the paraphrase. Store eight
digits from 1 to 5 after the supplied ID in the adjacent `.scores` file,
one candidate per line, for example `0000 45443434`. Every candidate must
appear exactly once. The acceptance rule uses all eight scores, requiring
a mean of 4 or more and a minimum of 3.

```sh
python -m experiments.zero.optimize_inkling --output "$out" score round1
```

Inspect errors and low scores, save an edited prompt under a fresh name,
then repeat the development run, packing and scoring with a new round label.
Pass all round labels to `lock` once. It selects the challenger with the
highest accepted count. Ties favor more accepted relevant stories, then more
valid drafts, then fewer repeated five-word openings.

```sh
python -m experiments.zero.optimize_inkling --output "$out" lock round1
winner=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["name"])' "$out/winner.json")
python -m experiments.zero.optimize_inkling --output "$out" run test baseline "$winner"
python -m experiments.zero.optimize_inkling --output "$out" pack test held baseline "$winner"
```

Score the held-out packets using the same rubric. Then run
`python -m experiments.zero.optimize_inkling --output "$out" report held`.
The report includes every draft, paired wins and losses, and a sensitivity
check excluding repeated development openings. Use fresh test stories if
the results inform another prompt edit.
