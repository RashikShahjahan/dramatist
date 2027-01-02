# One performance research on Apple Silicon

Codex proposes changes and interprets measurements. A local Python CLI
controls the experiment, runs each arm on Metal in a fresh process, and
selects the fastest confirmed implementation. Production training stays
on the original implementation. Each campaign has its own working file
and trial history.

## Prompts to paste into Codex

**Start small**

> Read experiments/one/autoresearch/program.md and follow it. Start a
> fresh campaign at runs/one-ar-01 with 30 minutes. Try up to three
> scheduling changes using existing MLX kernels only. Stop at block
> profiles and summarize the evidence.

**Run a longer search**

> Follow experiments/one/autoresearch/program.md in a fresh campaign
> at runs/one-ar-02 with a 480-minute wall budget. Optimize sustained
> 64K updates on this Mac. You may write custom Metal kernels using
> experiments/one/autoresearch/kernels.md. Prioritize reducing swap.
> Confirm promising candidates and report the winner. Leave production
> code and git unchanged.

**Resume or review**

> Resume runs/one-ar-02 following experiments/one/autoresearch/program.md
> within the existing deadline. If the deadline has passed, use
> experiments/one/autoresearch/review.md and report the results.

The deadline includes coding, idle time and evaluation. Codex must be
active to continue the loop. No separate agent service, API keys or job
scheduler are involved.

## Setup and commands

Use Python 3.12 and `uv pip install -e '.[one,train]'` in the project
environment. Run from the repository root. GPU jobs need Metal access.
The small checks initialize random weights locally. Profiles and larger
jobs require the pinned Olmicro 275M base in the local Hugging Face cache.
To populate an empty cache once, with network access, run

```sh
.venv/bin/python -c 'from huggingface_hub import snapshot_download
from dramatist.training.reference import BASE, REVISION, reference_hashes
snapshot_download(BASE, revision=REVISION, token=False, allow_patterns=[
    *reference_hashes("275m"), "tokenizer.json", "tokenizer_config.json"])'
```

An example control run with unchanged code follows.

```sh
run=runs/one-ar-control
.venv/bin/python -m experiments.one.autoresearch init "$run" --minutes 30
.venv/bin/python -m experiments.one.autoresearch check "$run" \\
  --hypothesis 'The template reproduces production' --prediction 'All probes pass'
.venv/bin/python -m experiments.one.autoresearch profile "$run" --kind delta --length 2048 \\
  --hypothesis 'Control versus itself' --prediction 'Similar time and identical peak'
.venv/bin/python -m experiments.one.autoresearch status "$run"
```

After editing only `$run/candidate.py`, repeat the relevant profile.
Use `--kind delta` or `--kind attention`. Supported lengths are 512,
2048, 8192, 16384 and 65536. A profile checks the candidate and measures
the first block of that kind from the actual model, including its MLP
and backward pass. It records the candidate Python lines executed on a
cold pass, then takes the median of three synchronized, untraced passes.

For a promising change in a longer campaign, supply the same folder and
a prediction appropriate to each stage. The controller checks the exact
parent and candidate digests before allowing the next stage.

```sh
.venv/bin/python -m experiments.one.autoresearch screen "$run" \\
  --hypothesis 'Less recomputation pays off at 64K' --prediction 'At least 5% faster'
.venv/bin/python -m experiments.one.autoresearch confirm "$run" \\
  --hypothesis 'The improvement survives reversed order' --prediction 'Both pairs improve by 5%'
```

## What is fixed

The sole candidate interface is `block(layer, x)` plus `MEMORY_MIB`
(1024–8192) and `CACHE_MIB` (0–1024). The block must return the same
differentiable function of the supplied layer and activations. Start
with [baseline.py](baseline.py). Self-contained MLX operations and inline
Metal source are supported. The ordinary trainer never imports a candidate.

The controller fingerprints the evaluator, reference training and model
sources and package versions. The worker verifies pinned weights, uses
the shared production update and constructs synthetic ChatML fixtures
with the pinned tokenizer. Each update supervises new decisions in one
right-padded 65,536-position window. Fixtures vary the target density
and alternate masked history with empty starts. No pilot, held-out data,
journal, teacher or W&B run is involved. The workload measures systems
performance only. Every run starts from the same BF16 base and fresh FP32
master weights and AdamW moments. Both stages use the same four-step
schedule with peak rate 5e-5. Confirmation uses a different fixture seed.

## Decision rules

- **Probe.** Every command that benchmarks a candidate first runs separate
  reference and candidate processes on new randomized four- and eight-head
  miniature models. Suffix changes must leave the prefix identical within
  each implementation. Compare tensor shapes and relative L2 errors per
  tensor with a denominator floor of 1e-8. Initial tolerances are 1% for
  hidden prefixes, 0.5% for loss, 2% for gradients, 5% for Adam state and
  10% for FP32 weight deltas. Small gradients near zero can change an
  Adam update's sign. These are screening heuristics, not a proof of
  numerical equivalence.
- **Profile.** Compare an output projection onto a random cotangent and
  each input and parameter gradient norm. The relative limit is 3% with
  an additional 0.01 absolute tolerance for the scalar projection.
- **Screen.** Run leader A then candidate B. Each performs a warmup update
  and a second timed update with live optimizer state. Check window digests,
  target counts, ten block calls, weight layout, finite values and matched
  learning rates. Allow 0.5% initial and 3% later loss drift, 5% relative
  drift in the vector of first-moment norms and 3% validation drift.
- **Confirm.** Run A, B, B, A in fresh workers. Each performs one warmup
  and three measured updates, then validates, exports and reloads a
  temporary checkpoint. Normal inference must reproduce validation loss
  within 1e-6 relative error. Validation, saving and diagnostics are outside
  the timer. Sixteen updates at two minutes each already take 32 minutes
  before checks and validation.
- **Select.** Use the ratio of median warm step times for equal work.
  Both pairs must improve throughput by at least 5% and at least the
  relative spread between control medians. Allow at most 5% extra peak
  MLX memory and 256 MiB extra system swap growth per pair. A `memory`
  result saves at least 10% peak memory in both pairs with at most 1%
  throughput loss and no additional swap growth. Only `keep` advances
  the speed leader. A screen alone can only yield `promising` or `reject`.

## Recovery and limits

Each `trials/<id>/` contains the exact candidate, request, worker logs
and, when available, probe errors, raw arm metrics and result. A request
without a result never promotes. After an interruption, check for a
still-running worker before retrying. Use `status` to find the last
accepted source. Changing the evaluator requires a fresh campaign.

A per-user lock serializes benchmarks. Workers run with offline Hugging
Face and disabled W&B. Local candidate Python is trusted code. Subprocess
isolation and drift checks prevent common mistakes, not malicious changes.
Review candidates before execution. The probe seeds are fresh, not secret.

Checks and profiles through 8192 require 1 GiB free. Longer profiles and
training require 6 GiB free on the system and output volumes. These
conservative defaults account for several GiB of swap seen on the 16 GB
M4. Workers stop below 768 MiB free, on a reported CPU or GPU speed limit
below 100%, or at the deadline. Per-process caps are 2, 10, 20 and 40
minutes for probes, profiles, screens and confirmations. Disk and system
swap are sampled approximately every two seconds. Other apps affect these
measurements and short peaks can escape detection. Missing thermal limit
fields do not establish that the machine is cool.

## Design references

[HyperInfraRSI](https://arxiv.org/abs/2612.05885) informed the separation
between diagnostic runs and full-update timing. [ATTUNE](https://github.com/amazon-science/attune)
informed the fixed workload, budget and independent checks.
[MetalBench](https://github.com/Lazarus-931/MetalBench) informed the
kernel workflow and serialized device access. This implementation uses
the existing Dramatist and MLX code directly.
