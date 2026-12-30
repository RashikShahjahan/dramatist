# Analyse and filter a completed run

```sh
dramatist filter runs/pilot
```

The [default rules](../configs/generation/filters.json) run locally, accept
JSON and multilingual replies, and skip marker judging. Environments can
end early. Filtering checks that the episode closed and compares whole
observation/action sequences for exact duplicates, so different observations
can elicit the same action. The remaining examples describe Zero's overrides.

Zero uses `qwen/qwen4-35b-a3b` via OpenRouter for alignment and bliss markers.
Set `OPENROUTER_API_KEY` (or `MARKER_API_KEY`) for uncached runs. Each valid
conversation costs one request plus any retries. The judge receives the
[marker rubric](../characters/zero/markers.md) and the numbered character
replies. Partner messages, personas, goals and simulation state stay local.

The judge labels each reply K (keep), A (assistant behavior) or B (mystical
drift). The filter requires one valid label per turn. Invalid responses
are retried and a persistent failure stops the run. The remaining checks
and simulator replay run locally. Raw files stay intact.

The outputs live under `runs/pilot/filtered/`.

* `markers/` caches the validated turn labels by conversation. The filter
  reuses them when the model ID, rubric and character replies match.
  Removing a cache entry causes another paid request for that dialogue.

* Open `review.html` to compare the corpus before and after filtering.
  Expand the sampled conversations to inspect up to five examples for
  each rule and outcome, including the point where the dialogue was cut.
* `summary.json` records the counts, diversity metrics and coverage of
  graph nodes, mood anchors and the 8×8 mood grid. Malformed conversations
  count as rejections and are excluded from the raw reply statistics.
* `train.jsonl` contains only the retained public exchanges. After review,
  use `dramatist train --data runs/pilot/filtered/train.jsonl`.

The [published rules](https://huggingface.co/datasets/movingcastles/zero-prod-6k#filtering-funnel)
and [analysis](https://movingcastles.world/posts/zero#3-2-analysis-filtering)
guide this reconstruction. The model-based marker checks are our addition.
The patterns and cutoffs below are our estimates.

1. Reject incomplete or malformed sequences. For valid sequences, check
   both speakers for leaked delimiters and punctuation loops. Check Zero
   for bullet markers at the start of a line, JSON objects and arrays,
   em dashes, non-Latin letters, emoji and roleplay actions such as
   `*stares*` at the start of a sentence. Ordinary punctuation and
   line breaks alone are allowed. Apply the judge labels and check for
   replies over 450 words, zlib ratios below 0.25 on at least 160 characters, and
   BLEU of at least 0.90 against earlier replies on at least 12 words.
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
