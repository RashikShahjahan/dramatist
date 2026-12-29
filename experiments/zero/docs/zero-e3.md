# Zero epoch 3 · Variant B

**Selected reward `zero-e3-b`.** All three sizes use four independent quality ratings per reply and one comparison of the four replies to the current prompt. Each comparison sees only that conversation and its alternatives. The scorer uses no historical memory, phrase or length deductions, or reward ramp. See [the research note](zero-e3-diversity.md) for the trade-offs.

All three policies start from the **original, unconverted Modal exports** on volume `dramatist-sft`, under `runs/zero-three-size-lora/{275m,450m,810m}/epoch-3`. The [selection manifest](../rl/zero-rl-selection.json) pins the BF16 weights at step 522, trained with rank-64 LoRA. The existing MLX trainer and evaluator read these files directly. The SFT training record uses `backend=cuda`.

The [diagnosis](zero-sft-diagnostics.md) uses 12,000 archived replies and 108 factual probes. The expanded study selected three **step-190** exports for the earlier RL comparison. Both step 190 and the continuation at step 300 have completed the 16-turn benchmark. The [current OpenZero playground](../../../docs/zero-serving.md) compares the epoch-three SFTs with original Zero 8B.

## Remaining checks for the selected models

Run `python -m scripts.modal.selected` for an offline preflight. With `--launch`, the workers share one Modal L4. They verify the original SFT, the completed RL run and the merged step-190 export. Each worker scores only the final reply on 200 fixed development histories using the step-190 adapter, checks the matching archived SFT protocol, then reports scores for both endpoints. The earlier 16-turn results remain separate.

The merged exports supply held-out loss on 122,200 targets from 300 conversations and 36 factual keyword checks. The probes repeat 12 questions with three seeds. Keyword hits can miss paraphrases or count contradictions. Use the separate reply judge to assess factual consistency.

For interpretation, the same worker obtains the pinned Olmicro base, checks the exact config and tokenizer, and measures four conditions on 200 common responses within each size. The conditions are the unprompted base, prompted base, SFT and step 190. Steering includes the standard controls plus two strengths of the step-190 change from base. Each size produces 820 responses, including the 20 direct-prompt checks. The 100 steering questions are separate from extraction.

After generation, `python -m scripts.modal.steering --launch` runs blind character and coherence scoring through free Inkling on Modal CPU. The judge sees the reference, question and response. Its scores use a different rubric from the reply benchmark. Use `python -m scripts.modal.selected --fetch` to retrieve reports under `runs/zero-e3-380/SIZE/variant-b` without any weights. The steering report is `interpret/report.html`.

## What each reward targets

| Model | Priority and example | Voice | World | Personality | Engagement |
| --- | --- | ---: | ---: | ---: | ---: |
| 275M | Keep identity consistent from the first challenge. “No. I am a man.” contradicts “Are you human?” and correctly rejects “Are you a program?” Check the poet and drawing. | 12% | 32% | 31% | 25% |
| 450M | Notice a changed request or an answer to an earlier question. Reward a specific refusal and moving on afterward. Distinguish four people from 34 flowers. | 15% | 24% | 21% | 40% |
| 810M | Allow a direct assertion when warranted. Respond to new details instead of reciting “I am a man.” Preserve the choice to enter, The Decision and the name Negazione. | 18% | 32% | 16% | 34% |

The [Variant B profile](../rl/zero-e3-b.json) reuses the [size-specific weights](../rl/zero-e3.json), removes the old penalties and strengthens the voice and engagement criteria. The profiles extend the four [Zero axes](../../../configs/rl/axes) with size-specific examples. The [scorer](../../../dramatist/rl/zero_repeat.py) takes four independent 0–10 ratings. An adequate answer earns about 6 and an exceptional one about 9. The judge sees the character reference, conversation and candidate. It sees no source labels, policy name, withheld reply or other ratings. Blank replies or two or more zero votes receive zero. Decisive violations include denying personhood, admitting machine identity and performing the requested errand.

### One comparison per group

The [comparison judge](../rl/zero-e3-b.md) sees a shuffled set of four alternatives and the history up to the visitor's last message. It returns four integers from 0 to 10. A justified repeat can receive full credit. Changing the wording of an already answered question earns little. Equally good answers can tie. The judge sees no quality scores, prompt labels, or examples from other conversations.

The [group scorer](../../../dramatist/rl/zero_group.py) maps scores back to the original order and caches the comparison with the exact candidates, history, judge and rubric. Only after combining scores does the trainer calculate relative advantages. A shared bonus applied equally to the whole group would cancel out during normalization.

After two unsuccessful array attempts, the sampler labels the same four shuffled positions A through D and asks for one score per label. It rejects duplicates, missing labels and invalid scores. The six-attempt limit still applies. The usage log records which format succeeded.

For each reply let **Q** be its weighted quality score on a 0–1 scale and **D** its comparison rating divided by ten. The starting formula is **Q × (0.8 + 0.2 × D)**. The 20% influence is a provisional choice shared by the three sizes. A quality score of zero stays zero. The training log records the difference between final reward and Q in the existing penalty field. All behavioral judgments come from Inkling.

The earlier `zero-e3-v1` runs are preserved separately. Their deterministic penalties and earlier-chat sample bank are inactive in Variant B. An emerging habit that appears only across unrelated conversations may escape this judge. Inspect that behavior in evaluation.

## Expanded training set

The [expanded manifest](../rl/zero-e3-380.json) pins a separate 380-prompt training set per size in `runs/zero-e3-380/SIZE/train.json`. The first 200 rows come from the original file in order. Each size keeps its own unchanged 200-row development split. The new rows extend the original distribution using largest-remainder rounding.

| Size | Identity | Identity follow-up | Task follow-up | World recall | Task or role | Engagement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 275M | 122 | 46 | 46 | 83 | 30 | 53 |
| 450M | 69 | 53 | 91 | 72 | 34 | 61 |
| 810M | 38 | 91 | 42 | 95 | 30 | 84 |

The [visitor designer](../expand_zero_e3.py) combines [new conversations](../rl/expand/) with training-side pressure cards and unused development openings. Some visitor scripts are shared across sizes. The [Modal collector](../../../scripts/modal/collect.py) samples each model independently from its original SFT export without a system prompt or judge. Raw replies stay in the local audit. The [exporter](../export_zero_380.py) validates the selected prefixes and packages only the splits, validation summaries, rubrics and study metadata. To reproduce the package from the archived draws and reviews, run `python -m experiments.zero.export_zero_380`.

Use `python -m scripts.modal.reinforce --expanded` for offline preflight. The expanded plans target one pass of 190 updates with two prompts per update and four replies per prompt. The reward and judge are unchanged. Expanded plans and future checkpoints use `runs/zero-e3-380/SIZE/variant-b/rl`. The default launcher and the benchmark commands below still refer to the original 200-prompt study.

### Expanded 16-turn comparison

Run `python -m scripts.modal.evaluate --matched expanded` for a local preflight of all three sizes. Adding `--launch` starts a paid Modal run. Each worker verifies all 380 training histories, the optimizer step and the original epoch-three SFT weights. It scores only step 190 on the same 250 fixed openings and 16 adaptive turns used for the earlier matched benchmark. The first visitor message is shared and later messages can differ across checkpoints.

The two reference scores come from the archived matched SFT and step-100 evaluations in `runs/zero-e3`. Step 100 refers to the end of the previous 200-prompt training run. Each worker checks the benchmark inputs, state hashes and sample counts before reusing scores. The three-way report includes changes from SFT and from the previous RL run.

Use `python -m scripts.modal.evaluate --matched expanded --fetch` to retrieve completed reports into `runs/zero-e3-380/SIZE/variant-b/eval/matched/modal/`. Receipts and outputs for this comparison stay under `runs/zero-e3-380`, separate from the previous study.

### Continuing the expanded run to step 300

Run `python -m scripts.modal.extend` to validate the continuation offline. Adding `--launch` starts one paid L4 with a worker for each model. A worker checks the saved step-190 optimizer and adapter state against the checksum used for the 16-turn benchmark. The continuation keeps the epoch-three reference policy, optimizer moments, Variant B settings, and shuffled prompt order. It processes 220 histories from the second pass. The original 190-step schedule decayed nearly to zero, so the continuation uses steps 191–300 of the 300-step cosine schedule, beginning at about 9.68e-6. The first 190 steps retain their original learning rates.

New outputs stay under `runs/zero-e3-380/SIZE/variant-b-300`. Checkpoints are saved at steps 225, 250, 275 and 300. After training, each worker loads the original SFT and attaches the step-300 adapter for 250 matched conversations of 16 turns. It reuses the archived SFT, RL 100 and RL 190 scores. Use `python -m scripts.modal.extend --fetch` to download the available comparison reports. The receipt under `runs/zero-e3-380/continuation-300-*.json` identifies the detached job.

## Original frozen data

Each size has **200 training and 200 development histories** in `runs/zero-e3/SIZE/{train,development}.json`. The table gives the counts in each split. These are types of challenge, including both failures and successful responses. They do not estimate the frequency of failure.

| Size | Identity | Identity follow-up | Task follow-up | World recall | Task or role | Engagement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 275M | 64 | 24 | 24 | 44 | 16 | 28 |
| 450M | 36 | 28 | 48 | 38 | 18 | 32 |
| 810M | 20 | 48 | 22 | 50 | 16 | 44 |

Visitor wording comes from development material and new scripts. The selected SFT produced the assistant turns locally without a system prompt. Review excluded contaminated histories, retried discarded branches and cut longer chats immediately before the target answer. The 450M and 810M training sets include 23 and 24 additional single-topic histories respectively. Each prompt ends with a visitor message. Only `messages` enters the policy. The withheld answer, review labels and raw draw hashes stay in the separate local `selection.csv` audit.

The [exporter](../export_zero_e3.py) checks the [six file hashes](../rl/zero-e3-data.json), source draws, exact quotas, factual topics, reserved variants and ChatML lengths. All 1,200 source cases are distinct. No normalized visitor turn crosses the train/development boundary. Screening also checks archived benchmarks, the SFT corpus and the [calibration pairs](../rl/zero-e3-pairs.json). Exact matching cannot exclude paraphrases. Development examples were selected for these risks, so use the matched benchmark for the final comparison.

Run these offline checks from the checkout with the local archives and retained tokenizers. The six unchanged files retain their original `zero-e3-v1` source tag. Select `--reward-version zero-e3-b` for training. The exporter refreshes `runs/zero-e3/zero-e3-b-datasets.zip` with the six splits, rendered rubrics, validation summaries, study configuration and digests. Use `--build` only to reproduce the splits from the reviewed draws.

```sh
.venv/bin/python -m experiments.zero.diagnose_zero_sft
.venv/bin/python -m experiments.zero.export_zero_e3
for size in 275m 450m 810m
do
  .venv/bin/python -m experiments.zero.calibrate_zero_e3 --size "$size"
done
```

The calibration manifests contain 24 synthetic groups per size, balanced across identity, tasks, world and repetition. Two extra alternatives contextualize each original labelled pair for the comparison judge. Only the labelled pair receives quality ratings. That makes 192 axis calls and 24 group calls per size for live calibration. Only the offline preflight ran. Prior calibration of the older 275M profile does not establish judge quality on these profiles.

## Launch training on Modal

Run `python -m scripts.modal.reinforce` from the project root to check the three plans without starting a job. Use a Python environment with Modal and the project dependencies for launch. Add `--launch` to start all three workers on one paid L4. The launcher requires the named Modal secret `dramatist-tinker` with `TINKER_API_KEY` and uses offline W&B logging. It uploads only the training splits alongside the code and profiles. Each worker verifies its original epoch-three export on the `dramatist-sft` volume.

The local receipt `runs/zero-e3/variant-b-modal.json` identifies the detached call. Check that call before moving the receipt for a retry. Workers save progress, judge records, recovery states and final exports under `runs/zero-e3/SIZE/variant-b/rl` on the volume. The latest optimizer state is copied at step 1 and every five steps. A retry resumes matching plans and skips completed exports. The app has a three-hour timeout. Evaluation is a separate operation.

For a single failed worker, first confirm that it exited and that its final sync succeeded. For example, `python -m scripts.modal.reinforce --resume-size 275m --from-step 19 --launch` starts a separate app for 275M only. Both the saved progress and the optimizer must match step 19. The app reuses saved rollouts and valid judgments. Its receipt includes the size and step, leaving the original call in place.

## Compare Zero checkpoints on Modal

The default launch covers 450M and 810M together. To run 275M independently, use `python -m scripts.modal.evaluate --size 275m --matched epoch --launch`. Its separate receipt is `runs/zero-e3/modal-evaluation-275m.json`. The launcher uses the benchmark archive specified for each size and rejects a second launch that overlaps an existing receipt. Use `--fetch --size 275m` to retrieve just that model's comparisons.

Run `python -m scripts.modal.evaluate` for an offline check in the Modal launcher environment. Use `--launch --matched epoch` for the two-stage run. The two sizes share one L4 and use the named Tinker secret. The launcher checks the original SFT exports and adapter step numbers on `dramatist-sft`. It never needs local weights.

For each size the benchmark compares step 0 (the original epoch-three SFT) to step 100 (one complete RL epoch). Each update uses two histories with four samples apiece. Before starting, the launcher checks the saved training batches against all 200 prompt IDs and verifies the optimizer step. Steps 25, 50 and 75 are recovery snapshots. The original development sweep is retained for analysis. Its earlier ranking does not select the full benchmark checkpoint.

With `--matched epoch`, the evaluator reuses completed development results and resumes the 250-conversation benchmark from the saved SFT records. It records the active targets in `matched/schedule.json`. The SFT and step 100 each run 16 turns from each fixed opening. Subsequent visitor messages adapt to each model. The matched break rate counts conversations with any confirmed break. For development only, omit the flag. Fresh development runs evaluate the two endpoints on 200 fixed histories each, scoring the last reply with reply-v2 and a separate confirmation for proposed character breaks.

The local receipt is `runs/zero-e3/modal-evaluation.json`. On Modal, each completed checkpoint updates `runs/zero-e3/SIZE/variant-b/eval/SUITE/comparison.md` and `comparison.json`. JSON includes deltas against the same size's SFT and per-scenario changes. Use `python -m scripts.modal.evaluate --fetch` to retrieve just these comparisons into the corresponding local `SUITE/modal/` directories. Per-step summaries, full cases and usage logs stay on the volume.

## Reopen a plan later

The three complete SFT directories are now [public on Hugging Face](https://huggingface.co/Rashik24/OpenZero-SFT-Epoch3) alongside the [training dataset](https://huggingface.co/datasets/Rashik24/OpenZero-SFT-6K). The local receipt `runs/zero-e3/verified.json` records the original repository name, pinned revision and file digests. The backup contains nine files per size under `275m/`, `450m/` and `810m/`, plus a README and checksums. The 18 local weight files were removed after verification. That cleanup included the earlier 810M RL export and two recovery states, which are outside this backup.

To restore just the original weight file into an existing local checkpoint directory, choose one size. The other checkpoint files and original Modal exports are retained.

```sh
size=275m
model="runs/zero-three-size-lora/$size/epoch-3"
run="runs/zero-e3/$size"
runs/lr-env/bin/modal volume get dramatist-sft "$model/model.safetensors" "$model/model.safetensors"
```

The following commands revalidate the saved plans offline. If weights are absent, previews rely on the pinned digest. Live runs require the original weight file and verify it before starting. Omit `--resume` only when preparing a new output directory. The trainer rejects a different size, tokenizer or prompt file. The evaluator checks the original training metadata and file hashes, the benchmark inputs and the RL plan.

```sh
.venv/bin/python -m dramatist reinforce --reward-version zero-e3-b \
  --model "$model" --prompts "$run/train.json" --output "$run/variant-b/rl" --resume --plan-only
.venv/bin/python -m experiments.zero.evaluate_zero_e3 --size "$size"
```

Training uses 100 updates, two histories per step and four rollouts each, covering all 200 histories once. Each update uses 32 quality calls and two group comparisons. This totals 3,400 initial requests per size before retries. The snapshots are steps 0, 25, 50, 75 and 100. Step 0 is the original SFT. For each later step the [evaluation script](../evaluate_zero_e3.py) applies the saved adapter to a fresh copy of that same SFT in memory.

**Live operation only.** The following options contact the free Inkling tier on Tinker. They require the `inkling` dependencies and credentials. The local evaluation archive supplies its pinned `ink.py` visitor and reply judge. To use the installed study dependencies, set `PYTHONPATH="$PWD/runs/zero-810m-inkling/env/lib/python3.12/site-packages:$PWD"` in the command environment.

- For judge calibration, add `--live` to the calibration command. Inspect disputed zero votes and pair rankings before training.
- For training, remove `--plan-only` from the matching resume command above. Keep `--resume`.
- For development, append `--live development --step 0` to the evaluation command and repeat with step 100. Compare only the newly sampled last reply on each fixed history, using the same seed across steps.
- For the final comparison, use `--live matched --step 0` and `--live matched --step 100`. Each of 250 fixed openings continues for 16 adaptive turns with seed 42, temperature 0.7, presence penalty 1.5, a 1,024-token limit and no system prompt. Compare to the archived SFT under the same protocol. The separate reply-v2 judge rechecks proposed breaks. Review identity failures, repeated questions and replies, factual consistency, fidelity, diversity and length before adopting an update.
