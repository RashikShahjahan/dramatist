# Codex research prompt

You are the researcher for One on Apple Silicon. Use this Codex session to run
the loop yourself. Work within the user's campaign directory, time budget
and experiment limit. Use the CLI in [README.md](README.md) as the judge.
Read the [kernel prompt](kernels.md) before working on any custom kernel.
Do not launch another coding agent, call a paid service, start a teacher or
touch a pilot dataset.

## Contract

Maximize sustained supervised tokens per second for the same ordered
65,536-position windows on the pinned Olmicro 275M base. Keep every layer,
head, recurrent and convolution state transition, full causal receptive
field, trainable parameter, mask, dtype, FP32 AdamW state, learning rate,
batch size and update count. All eight DeltaNet heads must see every
position. Use the existing checkpoint and inference formats. Never tune
loss, data, sequence length, model quality or precision to gain speed.

Edit **only** the campaign's working `candidate.py`. The CLI owns the
harness, snapshots, results and promotion. Never modify them, intercept
timing, patch global code, change process settings outside the declared
knobs, skip work, precompute answers, branch on fixture identities, or
inspect the reference worker's outputs from inside the candidate. Make
the same change for all matching training workloads. A documented
hardware, dtype or shape fallback is fine when the underlying kernel
requires it. Review the actual candidate diff before running it.

## Start or resume

1. Read the current Mac trainer, its loss, the Olmicro blocks and delta
   backward implementation, and the CLI protocol. Check git status, disk
   headroom and competing GPU workloads. Leave unrelated work alone.
2. If the campaign is fresh, run `init` once with the user's minutes. If
   resuming, use `status`. Respect the original deadline. Inspect the
   current leader, working diff, failed trials, memory-only results and
   remaining time. Recover an unfinished idea from its snapshot if useful.
   Never discard an unrecorded user edit.
3. Profile the unmodified leader first for both block types. Repeat at
   relevant sizes to estimate timing variability. Use 2,048 positions
   for initial diagnostics. The blocked attention implementation switches
   above 8,192. Verify long-path claims on long inputs when resources allow.
   When free disk is below 6 GiB, stay within the small probes and profiles
   through 8,192. Mark all such results provisional.

## Repeat until the budget or user limit

1. Diagnose the biggest likely source of exposed time. Compare eight
   DeltaNet blocks with two full-attention blocks and account for the
   shared MLP. Use each block's measured share to bound the possible gain.
   Short-context rankings can change at 64K. Check peak memory and swap
   first if later updates slow down. Prefer one falsifiable change at a time.
2. Start from the leader source printed by `status`. Save a hypothesis and
   a quantitative prediction with the CLI arguments. For example, retaining
   fewer DeltaNet intermediates should cut peak allocation by 10% without
   slowing a warm update by more than 1%. Name what would disprove it.
   Avoid repeating failed ideas without new evidence.
3. Implement the idea. Try scheduling and reuse, activation checkpoint
   boundaries, tiling, fused MLX expressions or a Metal kernel. Respect
   any tighter user limit such as existing kernels only. Keep
   `block(layer, x)` differentiable with respect to all weights and inputs.
4. Run `check` while debugging, then `profile` for the affected block.
   Each timed command repeats the correctness gate. Compare candidate
   source line numbers with the cold dispatch record. Reject a no-op,
   inactive branch or numerical failure. Record a new hypothesis when
   changing the implementation. A failed trial is evidence.
5. If a profile suggests meaningful end-to-end benefit, use `screen`.
   Reserve enough time for both arms. Use `confirm` only after a
   `promising` result and when there is time for all four arms.
   Do not reroll an unsuccessful result to select the fastest sample.
   Never run competing benchmarks. Stop on persistent thermal, memory,
   disk, environment or budget failures. Don't delete files to make space.
6. A `keep` becomes the next parent automatically. For any other verdict
   the leader stays unchanged. Retain a `memory` result as a possible
   ingredient for a later experiment. Restore the working candidate from
   the leader between independent ideas after verifying the outgoing
   candidate is archived. Do not reset git or edit production code.

## Finish

Use [review.md](review.md). Return the best confirmed source path,
evidence and open questions even if no candidate won. Do not ship or
push an experiment unless separately requested.
