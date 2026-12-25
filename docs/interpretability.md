# Compare training and prompting

This adapts [Moving Castles §7](https://movingcastles.world/posts/zero#7-mechanistic-interpretability)
to Olmicro-275M. We ask whether prompting and training move the model's
internal representations in similar directions and whether adding either
change to the original model evokes the character.

## Start before training

On Apple Silicon, install `uv pip install -e '.[interpret]'` and run these commands from the checkout.

```sh
dramatist interpret prepare
dramatist interpret extract
dramatist interpret analyze
dramatist interpret steer
```

Open `runs/interpret/zero/report.html` to inspect the plots and replies offline.
The default character is Zero. All stages take `--character` and `--output`.
Use the same values throughout. Only `prepare` requires a fresh run directory.
It downloads the pinned **base** used for training unless you provide
`--model /path/to/base`. The instruct control in the behavioural evaluation
has different weights, so it cannot serve as the parent in this comparison.

These commands make no judge calls. Before SFT, the report has a prompt
displacement, a baseline and two prompt steering conditions. It also shows
20 direct system-prompt responses alongside the corresponding baseline.
Check whether the model follows the prompt and whether the baseline already
repeats itself. A consistent change in activations alone cannot tell us
whether the model is playing the character.

## Add trained models to this run

```sh
dramatist interpret extract --sft runs/sft/epoch-3
dramatist interpret analyze
dramatist interpret steer
```

After reinforcement learning, add the merged descendant with
`dramatist interpret extract --rl runs/rl-sft/step-300` and rerun `analyze`.
You can also supply both checkpoints to one extraction. RL contributes to the
direction comparison. The published steering table uses the SFT and prompt
directions only. The [step-190 Modal study](../experiments/zero/docs/zero-e3.md#remaining-checks-for-the-selected-models)
also tests the RL direction at both strengths. For every size, the middle
window starts at one third of the depth rounded down and leaves the same
number of blocks untouched at the end. The random control uses all blocks
except the last.

Use descendants of the exact base in the plan. The code checks config,
tokenizer and checkpoint hashes, and checks ancestry where the training
metadata records it. Matching shapes cannot establish ancestry. To compare
a different SFT checkpoint, use a separate run. Completed activation files
and steering conditions are reused. An interrupted condition restarts.
The default seed is 42, set with `prepare --seed`.

## Optional scoring

**External judging can incur charges.** To score saved replies, set
`OPENROUTER_API_KEY` or `JUDGE_API_KEY` and run

```sh
dramatist interpret steer --judge
```

This uses the evaluation judge in `configs/evaluation/default.json`.
Use `--judge MODEL --judge-url URL` for a compatible endpoint including
`/v1`. Each request includes the rubric, character reference, question and
one reply, without the condition label. The count is 320 before SFT or 620
for a complete run before retries, including the 20 direct prompt checks.
Successful scores are cached, so adding SFT after scoring costs 300 new
requests. The judge and rubric are fixed once scoring starts.

Look at both the count of replies scoring at least 2 for character and the
mean coherence. Both scales run from 0 to 3. Stronger steering may generate
repetition that the judge mistakes for weak character cues. The report
includes every reply for inspection.

## What is measured

Olmicro exposes each block output to TransformerLens as `blocks.i.hook_resid_post`.
Extraction uses its activation cache, and steering uses scoped forward hooks.
The model runs in MLX. Hooked blocks exchange CPU tensors with PyTorch, which
adds synchronization during extraction and steered generation.
[TransformerLens on GitHub](https://github.com/TransformerLensOrg/TransformerLens)

1. **Prepare.** The [question sets](../configs/interpretability/questions.json)
   contain 200 extraction questions and 100 separate steering questions.
   The base answers the extraction questions once. We save the exact response
   IDs in `reference-responses.jsonl` to avoid decoding and re-encoding them.
2. **Extract.** Feed the same question and response IDs through each
   checkpoint. Only the prompted base gets the full character `control.md`
   system message. After each block, average the residual stream over the
   response tokens, excluding headers, question, system prompt and stop
   tokens. Each file in `activations/` contains 200 × 10 × 640 FP32 values.
   Each response has equal weight regardless of length.
3. **Analyze.** At each block subtract the base mean from each condition
   mean. Save this raw vector in `directions/`. Report its length divided
   by the length of the base mean, the cosine to the base before subtraction,
   and pairwise cosines between the changes. Compare embedding and output
   matrix rows for trained checkpoints. See `analysis/summary.json` and the
   standalone SVG charts.
4. **Check reliability.** Use 200 random splits into halves of 100, paired
   across conditions. The noise range measures the distance between a
   condition's two half means divided by the length of its full mean.
   The split-half cosine compares the two independent estimates of each
   change from base. Ranges use the 2.5th and 97.5th percentiles of the split
   results. The table averages over layers before taking percentiles.
5. **Steer.** Generate 100 responses per condition from the base with
   matched seeds. Compare no intervention with adding 0.125 or 0.25 times
   each block's SFT or prompt change at blocks 3–6. The random control adds
   0.25 times a random vector matched to the SFT length at each block
   from 0 through 8. These windows adapt the published 12–23 and 0–34
   windows to 10 blocks. The control waits for SFT. Results are stored
   under `steering/` as responses, optional judgments and a summary.

The full question lists, exact scoring prompts and some implementation
details were unpublished. We reconstructed the questions and scoring anchors.
We use training-style ChatML, BF16 inference, temperature 0.7, no presence
penalty and at most 100 generated tokens for both sets. Steering applies
after the block on both prompt processing and cached decoding. These are
choices for this replication. Absolute scores are specific to this setup.
