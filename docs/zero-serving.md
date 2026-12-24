# Serving Zero in the playground

The React website and its Python backend run on the Mac. Choose local MLX
or a private Modal Function. Both modes use the same composer, sampling
controls, per-model conversation history and streaming comparison view.

## Check the catalog offline

From the repository root, activate the project's Python environment. Run
the following to check the local files against [the manifest](../dramatist/chat/zero.py).
It lists missing files with known private backups and stops on a hash mismatch.

```sh
python -m dramatist.chat.zero_weights
```

| Size | Supervised | Reinforced |
| --- | --- | --- |
| 275M | Repaired epoch 1 | Custom400 step 300 |
| 450M | Repaired epoch 1 | Fresh400 step 300 |
| 810M | Epochs 1 and 2 | Inkling step 300 |

These seven distinct exports total about 7.8 GB of weights. The catalog excludes
training states, incomplete experiments and untrained base models. The two
810M SFT exports come from different revisions of the same private repository.
Keep `runs/zero-810m-inkling/rl/step-300` available locally for staging.
The other six exports have pinned Hugging Face backups.

Build the website once with `npm --prefix web ci` and `npm --prefix web run build`.
Both staging options below require a Hugging Face login with read access to
the private archives. Missing files download into the local Hub cache.

## Local MLX with all seven variants

The first command below downloads missing files and builds a directory of
links to verified local exports and cached files. Use a new directory.
Keep the source files and Hub cache available while using the links.

```sh
python -m dramatist.chat.zero_weights --local-dir runs/playground
dramatist playground --runs runs/playground
```

Open [the playground](http://127.0.0.1:8766). Local MLX sends no prompts to
Modal. Only selected checkpoints load into memory.

## Private Modal service

**The following setup transfers weights to Modal and can incur charges.**
Use the same authenticated Modal workspace and environment for staging,
deployment and the playground. Install the SDK alongside the project.

```sh
uv pip install modal==1.7.1
python -m dramatist.chat.zero_weights --upload
modal deploy scripts/modal/serve.py
dramatist playground --modal
```

The one-time upload verifies all files before opening a batch upload to
`dramatist-zero-weights-v1`. It sends just the weights, tokenizer,
configuration and pinned Olmicro source files. It does not overwrite
existing files. Reuse the volume for subsequent code deployments. If
changing the weights, update the hashes and use a new versioned volume.

The playground lists the catalog locally. When you send a prompt, the
Python backend uses the Modal SDK to invoke the private `generate` function
in `dramatist-zero-inference`. This requires access to the deployment.
No public inference endpoint or browser credentials are needed. The browser
keeps its history locally. Each submitted conversation is processed on Modal.
The generic OpenAI-compatible API flags are a separate backend mode.

The default comparison uses the three RL variants. Choose **Models** to
change the lineup. Try a short prompt with a low reply limit for a first
smoke test. The worker verifies and loads requested checkpoints lazily,
retains them while warm and creates fresh inference caches per turn.
Up to three models decode in alternating steps within one request.
The worker limits combined prompt and reply length to 8,192 tokens per
model and reply length to 1,024 tokens.

[The worker](../scripts/modal/serve.py) uses one L4 at most, one CPU core, 8 GiB
of host memory, zero minimum containers, a 30-second scale-down window
and a five-minute request timeout. Cold starts, weight loading and warm
idle time contribute to the bill. These settings do not impose a dollar
cap. Check [Modal pricing](https://modal.com/pricing) and workspace usage.
To stop serving, run `modal app stop dramatist-zero-inference`. The weights
remain in the volume. Restart `dramatist playground` without `--modal`
to return to local MLX.
