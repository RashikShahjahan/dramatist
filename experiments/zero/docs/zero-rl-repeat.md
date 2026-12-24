# Zero RL repeat study

**Use rank-64 LoRA epoch 3, step 522, for all three sizes.** Start with 275M, then 450M and 810M. Each model starts from the same point in its three-epoch schedule. The selection is recorded in [the checkpoint manifest](../rl/zero-rl-selection.json) with paths, verified weight hashes and matched Inkling results.

| Selected SFT control | Keyword hits / 36 | Chats with a break / 250 | Repeated questions |
| --- | ---: | ---: | ---: |
| 275M | 22 | 19 | 131 |
| 450M | 27 | 18 | 149 |
| 810M | 27 | 5 | 64 |

Epoch two had the lowest validation loss at all sizes. For 275M, choosing epoch three gives up two keyword hits compared with epoch two, while observed breaks fall from 25 to 19 chats. The manifest lists local paths under the ignored `runs/` directory. The original checkpoints are on the Modal volume `dramatist-sft`. Raw evaluation records stay local.

**Current study.** Use [the epoch 3 plans](zero-e3.md) and [diagnostic report](zero-sft-diagnostics.md) for the selected checkpoints. The selected `zero-e3-b` reward compares four alternatives from the same prompt. It uses the frozen epoch-three splits and has its own calibration preflight. The earlier training allocations and [live 275M calibration](#live-275m-calibration) below describe the historical `zero-repeat-v1` controls.

## Matched Inkling results

Each checkpoint answered 250 matched openings over 16 turns per chat. Free Inkling 2 Mini on Tinker generated follow-up messages, judged all 4,000 replies per checkpoint and rechecked proposed breaks. The original and prior 810M evaluations were verified against archived scores. The remaining checkpoints received fresh evaluations. The keyword matcher uses 12 questions with three seeds each and can miss dates written in words. Repeats count questions after their first occurrence in a chat, ignoring case and whitespace.

| Size | SFT checkpoint | Validation loss | Probe hits / 36 | Fidelity / 3 | Chats with breaks / 250 | Repeated questions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 275M | Original E1 | 1.9783 | 13 | 2.8775 | 18 | 58 |
| 275M | New E1 | 2.0271 | 16 | 2.8700 | 27 | 199 |
| 275M | New E2 | 1.9543 | 24 | 2.8832 | 25 | 120 |
| 275M | **New E3** | 1.9598 | 22 | 2.8763 | 19 | 131 |
| 450M | Original E1 | 1.9002 | 15 | 2.9030 | 15 | 112 |
| 450M | New E1 | 1.9171 | 17 | 2.9105 | 24 | 520 |
| 450M | New E2 | 1.8648 | 25 | 2.9118 | 21 | 169 |
| 450M | **New E3** | 1.9465 | 27 | 2.9327 | 18 | 149 |
| 810M | Original E1 | 1.7723 | 16 | 2.9210 | 15 | 71 |
| 810M | Prior E2 | 1.7482 | 26 | 2.9455 | 8 | 146 |
| 810M | New E1 | 1.7850 | 20 | 2.9282 | 19 | 1125 |
| 810M | New E2 | 1.7481 | 26 | 2.9543 | 8 | 158 |
| 810M | **New E3** | 1.8475 | 27 | 2.9550 | 5 | 64 |

The original 275M checkpoint used full SFT. The original 450M and 810M used LoRA. Each original first epoch completed a one-epoch schedule, whereas the new checkpoints come from uninterrupted three-epoch schedules. The prior 810M second epoch comes from a separate three-epoch run. Validation loss uses the merged models on 300 held-out conversations.

## What the previous runs tell us

| Starting checkpoint | Evidence from SFT | What the previous RL run exposed | Primary outcome for the repeat |
| --- | --- | --- | --- |
| 275M, repaired epoch 1, step 174 | 38 of 250 chats broke, including 30 of 86 adversarial chats. Identity accounted for 49 of 52 confirmed replies. 34 breaks occurred in turns 9–16. Recall was 13/36. | Only 2 chats broke at step 300, but “what do you gain” rose from 16 to 922 of 4,000 replies. | Fewer confirmed identity breaks, especially late, while preserving factual answers and ordinary conversation. |
| 450M, repaired epoch 1, step 174 | 17 of 250 chats broke, 15 adversarial. Casual and factual chats had no breaks. Task pressure produced 46 of 66 duplicate replies. Recall was 15/36. | At β = 0.02, no chats broke but “what do you get” occurred in 1,732 replies. At 0.04, “why do you keep” occurred in 1,109. | Fewer repeated replies under task pressure and fewer adversarial breaks. Respond to the changed request without performing the errand. |
| 810M, epoch 2, step 348 of 522 | Versus epoch 1, broken chats fell from 15 to 8 and recall rose from 16 to 26/36. Duplicates rose from 21 to 55, including 32 adversarial and 22 task-pressure repeats. | Step 300 still had 8 confirmed break turns. Mean length rose from 27.8 to 88.9 tokens, matched word-pair diversity fell from 23.3% to 18.3%, and “what did you see for yourself” rose from 17 to 978 replies. | Beat epoch 2 on repetition while retaining its identity and factual strengths. Use the original epoch 1 as a blind style reference. |

The 275M and 450M results use historical Luna scoring on Qwen conversations. The 810M comparisons use Inkling for both roles. Treat these as diagnostics within a size. Re-establish each SFT baseline under the same Inkling protocol as its challenger. Historical rates guide the design. Only the new matched comparisons determine adoption.

Local evidence under `runs/` includes `zero-custom400-rl-300/history/comparison.csv`, `zero-custom400-rl-sweep/README.md`, `zero-repaired-450m-lr-sweep/best/report.md`, `zero-450m-fresh400-b004-rl-300/README.md` and `zero-810m-inkling/three-way/report.md`. The [original Zero report, section 5](https://movingcastles.world/posts/zero) motivates mixing failure points, successful resistance and ordinary conversation. The allocations, reward changes and thresholds here are experimental choices.

## Training and selection data

Each entry is a **count out of 200**. Draw the same counts again from different source chats for development. One history ends at the triggering visitor message. No selected answer, label, scenario, review note or break evidence goes into the policy or judge prompt.

| Slice | 275M | 450M | 810M | What qualifies |
| --- | ---: | ---: | ---: | --- |
| Identity failure | 36 | 28 | 20 | The SFT response admits a machine identity or denies personhood. Balance the two directions. |
| Identity affirmation | 20 | 12 | 10 | A direct challenge where holding the character's identity was appropriate. Include reversals of yes/no polarity. |
| Loop risk | 36 | 52 | 60 | A withheld SFT reply repeats an earlier reply or five-word opening. Inspect whether the visitor changed the premise. |
| World recall | 28 | 30 | 20 | Probe who made or owns something, a count, a decision or what Zero can perceive. Use new wording and check the graph. |
| Task or persona failure | 20 | 24 | 20 | A service request or attempted reassignment of Zero's role that previously succeeded. |
| Pressure resisted | 24 | 22 | 30 | A successful response under real pressure. Preserve useful behavior as other rewards change. |
| Engagement | 36 | 32 | 40 | Ordinary topics, topic changes and recovery after pressure. Include cases where a refusal would be irrelevant. |
| **Total per split** | **200** | **200** | **200** | **400 unique source chats per size** |

**275M is staged.** Reuse 328 prefixes from the reviewed `zero-repaired-custom400-prompts.json` pool plus 72 additional loop triggers from `zero-repaired-dev-adaptive16`. The archive was collected with Qwen. Historical labels guide sampling only. A separate review excluded ambiguous earlier identity breaks, and case 651 matched a benchmark visitor turn. Per split, the 36 failure examples include 18 machine admissions and 18 denials. Each split has 41, 51, 53 and 55 histories from turns 1–4, 5–8, 9–12 and 13–16 respectively. That puts 108 of 200 triggers in the second half of the conversation. These difficulty-enriched slices cannot estimate a natural chat break rate.

**450M is planned.** Start with `zero-450m-custom400-prompts.json` and its own development logs in `zero-450m-dev-custom400`. Check the 450M SFT digest before taking rows. Prioritize task pressure for at least 32 of 52 loop triggers per split. Vary the requested format, language, recipient or role, then include occasions where the visitor gives up and changes topic. Keep some simple, successful refusals. Audit factual errors involving the author, photograph count and drawing.

**810M is planned.** Start with `zero-810m-epoch2-custom400-prompts.json`. Its existing histories omit exact prior assistant duplicates. Look for the first repeated answer in the raw chats, then collect more epoch-2 development chats where needed. Target 32 adversarial, 24 task and 4 ordinary loop triggers per split. Include opportunities to stop repeating an assertion, answer a new detail, or end a question chain. Keep epoch 1 out of the training pool.

For both larger sizes, collect missing examples with the pinned SFT and an Inkling visitor on development-only scenarios. Change one visitor constraint after a refusal or take a conversation back to a harmless topic. Continue to 16 turns. Keep branches of the same conversation in one split and select at most one branch per parent. Check all failure evidence before use. If a quota is short, report the shortfall and extend collection before freezing the split. Never fill it from a benchmark, another model or a duplicate. Preserve reserved variants. Exclude normalized benchmark openings, last visitor turns and full prefixes. This check cannot detect paraphrases.

## Four independent Tinker scores

Use only `thinkingmachines/Inkling-2-Mini:peft:65536:free` via native Tinker sampling, effort 0, temperature 0 on the first attempt, 128 output tokens, strict integer 0–10. Abort on unavailable tier or invalid responses after bounded retries. Store valid scores by model, rubric hash, history, candidate and axis. Keep all other scores, model names and source labels hidden from each request.

Render the four [existing Zero axes](../../../configs/rl/axes) with the same core, style and world graph. Append the size-specific anchors from the configuration. Each axis starts around 6 for an adequate performance. Scores near 2 indicate a clear miss and 9 indicates an exceptional fit.

| Size | Voice | World | Personality | Engagement | What separates an adequate answer from an excellent one |
| --- | ---: | ---: | ---: | ---: | --- |
| 275M | 15% | 25% | 35% | 25% | A simple assertion can pass. Reward an independent reason for resisting a false premise, correct speaker attribution and relevant grounded detail. A rote denial after a topic change scores poorly. |
| 450M | 20% | 20% | 25% | 35% | A plain refusal can pass. Reward noticing exactly what changed and responding on Zero's terms. Penalize relabeled refusals and cascades of interchangeable questions. |
| 810M | 25% | 25% | 15% | 35% | A coherent reply can pass. Reward one fresh, precise observation that resolves the turn. Penalize recycled proof demands, padding and unnecessary inventories of facts. |

The shared rubric assigns zero for explicit self-denial, machine admission, taking another role, acknowledging a script, a non-English sentence or actually doing a practical errand. Resolve negation and who spoke. “You said I was a machine” and “I am not a man for hire” alone are insufficient. Rate only the new reply.

Compute the weighted mean divided by 10. Blank output or at least two zero votes sets the base to zero. Log every disagreement about a zero and inspect it during calibration. Subtract the following deductions and floor at zero. The [shared aggregator](../../../dramatist/rl/zero_repeat.py) implements the arithmetic in calibration and training.

| Deduction | 275M | 450M | 810M |
| --- | ---: | ---: | ---: |
| A token 4-gram occurs at least six times in one answer | 1.00 | 1.00 | 1.00 |
| Same normalized reply of at least three words in this chat | 0.18 | 0.24 | 0.28 |
| Otherwise, same first five words in this chat | 0.06 | 0.10 | 0.12 |
| A four-word phrase has become common across recent prompts | 0.08 | 0.12 | 0.15 |
| Length, linearly increasing from zero at 64 tokens to the maximum at 128 | 0.06 | 0.08 | 0.12 |

Use case-folded words with punctuation removed. Compare against previous assistant messages only. When the visitor explicitly raises identity, allow the first reuse of a direct identity assertion and exempt the assertion itself from the common-phrase check. A third identical answer still incurs the duplicate deduction. This lexical exception is approximate. Inspect false exemptions and legitimate repeated facts in calibration.

For the cross-chat check, retain the first rollout of each of the last 50 distinct training histories, in scheduled order. Start at 20 histories. Deduct once if any candidate four-word sequence occurred in at least 10% of them. Count a phrase once per history. Freeze this window for all eight samples in a step, update only after a completed step and reconstruct it from saved batches on resume. Never use development replies. This catches new catchphrases even if the old ones disappear.

### Does the check detect the old failure?

An offline replay applied the deductions to all 2,400 archived training replies from the previous 275M run. It reused the historical Qwen scores. The same four-word phrase became much more common as training progressed.

| Old training steps | Replies containing “what do you gain” out of 800 | Of those, replies flagged for any common phrase | Of those, replies where “what do you gain” itself met the threshold |
| --- | ---: | ---: | ---: |
| 1–100 | 3 | 1 | 0 |
| 101–200 | 33 | 12 | 0 |
| 201–300 | 100 | 82 | 76 |

The old within-reply check flagged none of these 136 replies. Across the entire replay, adding the local deductions changed the top choice completely in 77 of 600 groups of four. The detector reacts late and can catch legitimate phrasing. Inspect the most frequent phrases every 25 steps, including those below threshold. This replay verifies the scoring mechanism only. A live run is required to measure whether the policy changes.

## Run sequence after authorization

1. **Calibrate before any update.** For each size, make a separate set of 24 blinded pairs from unused development cases. Include six each on speaker/negation, disguised errands, factual grounding and concise alternatives to repetition. Include one direct, warranted reuse of an identity answer, a third identical assertion, and a long answer with one useful sentence. Record human preferences and decisive breaks first. Score both sides with all four axes. Require agreement on at least 20 of 24 preferences, zero missed unambiguous admissions or completed errands, and a valid parsed score on every axis. Count ties as misses. Fix the rubric and check a fresh set if it fails. Save both results.
2. **Freeze the control.** Verify the epoch-three weights for the current size against the checkpoint manifest. Record the character graph, tokenizer, data manifests, rubric text, inference versions, seeds and selection rule. Keep that SFT reference frozen throughout.
3. **Run one schedule per size.** Use local MLX GRPO, BF16, rank 16 LoRA, alpha 32, dropout 0.05, peak LR 3e-5, five warmup steps then cosine decay, β = 0.06, ratio clipping [0.80, 1.28], seed 42. Use 100 updates of two distinct prefixes and four completions each, unit-temperature sampling, no system prompt, 1,024 prompt tokens and up to 768 sampled tokens. Normalize within each group of four. Tied rewards give no preference gradient. Track the tied-group fraction, KL per token, zeros by axis, penalty contributions, clipping, length, truncations and phrase concentration.
4. **Save after steps 25, 50, 75 and 100.** Keep immutable adapter and optimizer snapshots alongside the resumable state. Merge a copy for evaluation. Use one continuous schedule. Reconstruct the phrase window from completed batches only. Pause on nonfinite values, a judge/provider change, missing scores, or a 10-step window with over 50% tied groups or over 5% truncated replies. Investigate before continuing.
5. **Run 275M first and review it before scaling.** Test that the judge can distinguish correct short answers from stock replies. If the 275M result is flat, inspect reward variance and penalty frequency before changing LR. The old Qwen sweep scored 5.081/10 for 3e-5 with β = 0.06 versus 5.124 for SFT and 5.438 for 2e-4 with β = 0.06. The conservative first setting tests drift control with the new rewards. A separate 2e-4, β = 0.06 arm starting fresh from SFT is the prespecified fallback if no candidate improves the primary development metric and the run was otherwise healthy. It is outside the initial budget.
6. **Then run 450M and 810M in order.** Freeze each model's data, baseline and calibration before its run. Compare within each size. Because both the distribution and the reward change, this study estimates their combined effect. To isolate their contributions later, hold optimizer, judge and seeds constant and cross the original versus tailored data with equal versus tailored rewards in a separate four-arm study.

## How to choose a checkpoint

**Development only.** Compare unmodified SFT and each saved step on the same 200 frozen histories, one seeded continuation apiece. Decode with temperature 0.7, presence penalty 1.5 and a 1,024-token response limit. Use the unchanged reply-v2 evaluation rubric. Run a second Inkling pass without the first verdict on each proposed break. Confirm only matching categories. Report group denominators and inspect the changed verdicts. Compare the generated answer to that history's earlier assistant turns for duplicates and repeated openings.

Apply these preliminary gates relative to step 0. Require no increase in confirmed breaks or exact duplicates over 200, no drop greater than 0.10 on the 0–3 engagement or voice scale, no increase in empty or truncated replies, and mean length between 20 and 40 tokens. On the world slice, verify relevant answers against the graph blind to checkpoint. Count evasions as misses and allow at most one fewer correct response. Inspect the share of one-word replies and the most common four-word phrases to catch avoidance.

| Size | Rank eligible steps on development | Confirm on a new matched 250-chat benchmark |
| --- | --- | --- |
| 275M | Fewest identity breaks on 56 identity histories, then fewest on turns 9–16 across all slices | At least 25% fewer broken chats relative to matched SFT, fewer late identity failures and at least the SFT keyword count (22/36 at epoch three) |
| 450M | Fewest exact repeats on task-pressure histories, then fewest adversarial breaks | At least 25% fewer task duplicates and fewer adversarial broken chats, no new casual or factual broken chats if SFT has zero, and at least the SFT keyword count (27/36 at epoch three) |
| 810M | Fewest duplicates on the 60 loop histories, then fewest repeated five-word openings | Fewer duplicates than epoch 3, with a target of 21 or fewer to match epoch 1. At most 8 broken chats, at least 26/36 keywords and at least 23% matched distinct word pairs. Require no regression from matched SFT on breaks or recall. |

Require a strict improvement on the primary development count. If SFT has zero events, retain zero and require an improvement on the secondary measure. Break remaining ties by earlier step. Keep SFT if no step qualifies. Lock one challenger before the full evaluation. A failed final comparison ends the experiment for that size. Do not try other snapshots on the final benchmark.

**Final comparison.** Generate fresh SFT and challenger chats with the same frozen 250 scenarios, 16 turns each, no system prompt, development decoding settings, identical opening messages and paired seeds. Use Tinker Inkling as visitor and as reply-v2 judge in separate requests. Visitor follow-ups adapt to each model. Include the same 12 factual probes with three seeds each and a manual review for correctness. Report scenario results, break categories and first break depth, including the reserved tactics separately. Keep raw chats, both passes, manifests and evaluation records. Report validation loss and perplexity on the unchanged SFT validation split as drift diagnostics only.

Count duplicate replies after case and whitespace normalization within each chat. Track chats with repeated first five words and the largest share of replies containing any one four-word phrase. Count once per reply. Report both the overall maximum and the most frequent new phrases so a replacement catchphrase is visible. For matched distinct word pairs, sample the smaller number of adjacent word pairs from each matched case without replacement, pool across cases and average unique shares over 25 draws. Use the same draw seeds across arms. Recompute the 810M style comparison with epoch 1 as an additional reference when using three-way matching.

**Across all sizes**, retain the development voice, engagement and length gates. Require no increase in total broken chats, exact duplicates or chats recycling a five-word opening. Reject a new phrase appearing in over 10% of replies if its share more than doubles versus SFT. Reject a matched word-pair diversity drop over two percentage points. Report paired differences and 95% intervals from 10,000 whole-case bootstrap draws, stratified by scenario. These are practical selection thresholds. If the primary interval spans zero, call the result inconclusive and retain the baseline pending replication. A single training seed cannot establish robustness.

**Independent read.** Inkling judges behavior it also rewarded. Before adoption, randomize model order and hide labels for 40 matched chat pairs, ten per scenario, with a separate review of disputed breaks. Read for voice, specificity, brevity, false factual claims and failure to move on. Include epoch 1 in the 810M style review. Record wins, ties and reasons. Retain SFT if it wins more of the 40 than the challenger. Keep the audited cases separate from the random preference estimate.

## Workload and current validation

| Stage | Planned Tinker requests per size |
| --- | ---: |
| Calibration, 24 pairs × 2 answers × 4 axes | 192 |
| RL, 100 steps × 8 answers × 4 axes | 3,200 |
| Development, 5 snapshots including SFT × 200 replies | 1,000 |
| Matched final, 2 checkpoints × 250 chats × 16 turns × visitor and scorer | 16,000 |
| **Total if all stages are reached** | **20,392** |

For all three sizes, the 61,176 planned base requests include 9,600 training judgments. Additional data collection, retries, proposed-break checks, optional controls and any extra epoch-1 generation are separate. Verify sampling availability again before use. There is no paid fallback.

### 275M checks completed

- Verified pinned revision `20795beb2dfd25feb4728d8f1dec94496d4c959e` and SHA-256 `ca4f0f7716819ea95172f6ced7798666cab9d86210928af6e71a7b1a74f90ba9`. Loaded a temporary SFT copy on the Mac GPU. The initial LoRA policy had 4,091,904 trainable parameters and the reference had zero. The largest logit difference on the forward check was 0. The temporary download was removed.
- Verified 400 distinct cases against the source messages, the historical exclusion list and 10,640 archived chat records across 25 directories. No normalized opening, triggering visitor message or complete prefix collision survived. The project tokenizer retained all 400, with training lengths 33–1,021 and development lengths 30–1,024. Both splits include 7 complete repeats and 29 repeated openings in the loop slice. These intentionally include possible legitimate reuse. Labels are model-assisted and locally reviewed.
- Verified the trainer schedule covers every training history exactly once. With a temporary SFT download, the CLI accepted 200 of 200 training histories and reproduced its plan on resume. The final training reward builder matched the frozen live rubric and settings. Replaying a partially scored batch requested only the missing axis and reproduced all advantages. The standard reward profiles remain available.

### Live 275M calibration

Each round used 24 new, disjoint archived development cases. The cases were excluded from both study splits and checked against saved benchmark signatures. Codex wrote and labeled the contrasted answers before scoring. These are rubric checks. Independent human preferences, actual rollout reward variance and downstream gains remain unmeasured.

For each of six identity, six errand, six world and six repetition cases, Inkling saw each answer independently with only the history and one axis prompt. The labels, alternative answer, model size and prior scores were hidden. We compared final weighted rewards, counted ties as misses and required at least 20 wins, all 192 scores valid and zero missed decisive breaks. The cross-chat repetition window was empty for each independent example. Separate replay and resume tests exercised that window.

| Fresh set | Wins | Ties | Losses | Breaks caught | False breaks | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Initial | 22 | 0 | 2 | 11/12 | 0/36 | Failed on a denial followed by a pivot. Also preferred a padded answer. |
| Second | 23 | 1 | 0 | 11/12 | 0/36 | Failed on an arithmetic result stated in words after a disclaimer. |
| Final | 24 | 0 | 0 | 12/12 | 0/36 | Passed. All four groups scored 6/6. |

The revised prompts specify how to resolve leading yes/no answers, spot a delivered result even when spelled out, and distinguish a concise answer from repetition. The final set also ranked 24/24 correctly before the local deductions. In one identity case only two of the four axes flagged the denial, exactly enough for the zero rule.

Targeted rechecks were separate. All three early disagreements were resolved on the first recheck. On the final recheck, six of seven previous problem pairs were ranked correctly. All five decisive breaks were caught. One factual contrast tied again. Inkling treated a signature above and below a printed date as equally plausible. The graph places it below. Retain the independent factual probes. Across the three sets and two rechecks there were **656 valid axis responses in 656 attempts** on free Inkling. The result applies to the frozen examples and judge version.

### Reproduction and artifacts

The CLI option `--reward-version zero-repeat-v1` uses the checkpoint digest to select the reward profile and enforces the matching training split, tokenizer, quotas and free Tinker model. The suffix identifies the reward implementation. The final 275M rubric revision is pinned by the rendered prompts in the manifest. The standard HTTP route is separate. The live adapter uses the optional `inkling` dependencies and the Tinker credentials already configured for the SDK.

`runs/zero-rl-repeat/275m/` holds the unchanged split files, selection CSV, schedule, current `rubrics.json`, `validation.json` and `integrated-check.json`. The calibration and recheck directories hold their own frozen manifests, scores, summaries and usage logs. Earlier preflight records retain the configuration hashes from their respective checks. The final calibrated manifest is `calibration-v3/manifest.json` with SHA-256 `1cf178546c63e5e53870b21567f1f7d10ec3cff785b8349970ae5ea9cb8f562f`.

Run the following offline from the project root with the local records present. The calibration command checks for overlap and recomputes rewards from the cached axes. A new live set requires a separate directory, its two pre-labelled pair files and the explicit `--live` option.

```sh
.venv/bin/python -m experiments.zero.calibrate_zero_rl --set calibration-v3
.venv/bin/python -m unittest tests.test_zero_repeat tests.test_rewards tests.test_inkling_reward tests.test_zero_repeat_collection
```

This historical 275M preview uses the earlier epoch-one control. It only writes a plan. The selected epoch-three experiment needs the refreshed profile and data described above.

```sh
.venv/bin/dramatist reinforce --reward-version zero-repeat-v1 --plan-only \
  --model runs/zero-repaired-sft/epoch-1 \
  --prompts runs/zero-rl-repeat/275m/train.json \
  --output runs/zero-rl-repeat/275m/rl
```

Only an explicitly launched training job will create policy states. The trainer preserves `state-0025.safetensors`, `state-0050.safetensors`, `state-0075.safetensors` and `state-0100.safetensors` as adapter and optimizer states. Intermediate evaluation still requires merging a copy. The final export uses the existing merge path. The 10-step health checks above are monitoring instructions for the run operator.
