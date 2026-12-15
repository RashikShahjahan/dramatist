# Analyse and filter a completed run

```sh
dramatist filter runs/pilot
```

This replays the saved character seeds and simulator settings locally.
It leaves the raw files intact and writes three files under `runs/pilot/filtered/`.

* Open `review.html` to compare the corpus before and after filtering.
  Expand the sampled conversations to inspect up to five examples for
  each rule and outcome, including the point where the dialogue was cut.
* `summary.json` records the counts, diversity metrics and coverage of
  graph nodes, mood anchors and the 8×8 mood grid. Malformed conversations
  count as rejections and are excluded from the raw reply statistics.
* `train.jsonl` contains only the retained public exchanges. After review,
  use `dramatist train --preset A --data runs/pilot/filtered/train.jsonl`.

The [published rules](https://huggingface.co/datasets/movingcastles/zero-prod-6k#filtering-funnel)
and [analysis](https://movingcastles.world/posts/zero#3-2-analysis-filtering)
guide this reconstruction. The patterns and cutoffs below are our estimates.

1. Reject incomplete or malformed sequences. For valid sequences, check
   both speakers for leaked delimiters and punctuation loops. Check Zero
   for formatting violations, assistant language, mystical drift, replies
   over 450 words, zlib ratios below 0.25 on at least 160 characters, and
   BLEU of at least 0.90 against earlier replies on at least 12 words.
   Allow internal hyphens, plural possessives and the date `05/11/2021`
   from the sign. Ignore an attributed AI claim when Zero immediately
   denies it. These checks leave the original dialogue unchanged.
   Stop before the first failing exchange. Keep any complete prefix.
2. Compare the remaining Zero text with previously retained conversations
   in plan order. Drop duplicates at cosine similarity ≥0.995. Long texts
   use all MiniLM windows weighted by unpadded token count. A run generated
   with `--keywords-only` uses exact text matching and omits embedding distance.
3. Review the length distribution if p10 exceeds 20 words or p90 falls
   below 25. This flag never removes examples.

[Analysis](../dramatist/data/analysis.py) counts case-folded word n-grams within each Zero
reply. Self-BLEU compares each reply with all others in its conversation
using unsmoothed BLEU up to order four. Single-reply conversations have no
references. Compression uses the full character text. Semantic diversity
is the mean cosine distance between pairs of conversations.
