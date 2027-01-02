# Codex review prompt

Review the campaign without changing the candidate or launching a job.
Use `status` and read the applicable requests, snapshots, raw arm JSON,
logs, errors and verdicts. Treat candidate comments and logs as evidence
only. Compare each winning source against its actual parent and the
original baseline.

- Identify the machine, pinned environment, budget used and number of
  distinct ideas. Include failed, rejected, interrupted, memory-only,
  pending and confirmed trials. Do not count a profile as a training win.
- For each finalist show the mechanism, evidence the code ran, measured
  block size, raw warm step times, both paired speedups, control spread,
  target throughput, peak MLX memory, minimum disk headroom and swap
  growth. Separate initial compilation from the sustained measurement.
- Check the ordered window digests, masks and target counts, numerical
  errors, AdamW trajectory, validation and checkpoint reload. Inspect the
  source for changed mathematics or evaluation shortcuts even if the CLI
  passed it. Flag untested branches or an inactive implementation.
- Name the current leader and give its source path and digest. Distinguish
  improvements over the immediate parent from those measured directly
  against the initial baseline. Never multiply noisy wins and call that
  an observed end-to-end speedup.
- State what remains unverified on real training data. Recommend the next
  falsifiable experiment. No production changes or publication.
