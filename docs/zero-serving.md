# Serving Zero in the playground

The React website and its Python backend run on the Mac. Choose local MLX
or a private Modal Function. Both modes use the same composer, sampling
controls, per-model conversation history and streaming comparison view.

## Current Modal selection

Open [the playground](http://127.0.0.1:8766). New sessions start with Zero
275M, 450M and 810M at **Variant B step 190**. Each model trained for one
pass over its 380 histories. In **Models**, choose a size pair to compare
that model with its own epoch-3 LoRA SFT. **All RL** restores all three.
Apply the selection to begin a new conversation. Older chats keep their
original model IDs.

Build the UI and start the backend in a Python environment with the project
and Modal SDK installed. The backend needs access to the private deployment.

```sh
npm --prefix web ci
npm --prefix web run build
dramatist playground --modal
```

To deploy changes to [the worker](../scripts/modal/serve.py), run
`modal deploy -m scripts.modal.serve` from the repository root. The private
`dramatist-zero-step190` app mounts `dramatist-sft` read-only. It verifies
the [selected hashes](../dramatist/chat/selected.py) before loading any model.
The original exports stay on Modal. Chat uses MLX on an L4, the same Olmicro
implementation as the evaluator. It needs no judge credentials.

The local backend makes one private RPC per message. Each selected model
gets its own conversation history and sampling state. The worker serves
at most three variants per request and limits replies to 1,024 tokens.
The browser stores history locally. The app has no public endpoint.

Inference can incur charges for a single L4, one CPU core and 8 GiB of
host memory. The worker scales to zero after 30 seconds idle and has a
five-minute request timeout. Cold starts include weight verification.

## Historical local catalog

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
Staging these historical exports requires a Hugging Face login with read access to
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
