# Dramatist

Simulate characters, generate and filter conversations, train an Olmicro model and evaluate it against a character profile. The bundled example is Zero.

Fine-tune [Olmicro](https://huggingface.co/allenai/olmicro-275m-base)
on [Zero](https://huggingface.co/datasets/movingcastles/zero-prod-6k) with
MLX-LM on Apple Silicon or [PyTorch on a Modal GPU](docs/training.md#modal-gpu-training).
Modal supports full SFT and LoRA for 275M, 450M, 810M, 1.4B and 2.7B.

## Setup

Use Python 3.12 on a Mac with Metal. For a fresh checkout, run

```sh
uv venv --python 3.12
uv pip install -e .
source .venv/bin/activate
```

## Start here

```sh
dramatist simulate --character zero --keywords-only "Who signed below the date?"
dramatist generate --character zero --partner-profile default --plan-only --output runs/pilot
dramatist evaluate --character zero --plan-only --output runs/eval/check
```

Preview plans can download PersonaHub. Use `--personas FILE` for a local source.
**Running generation or evaluation without `--plan-only` can incur API charges.**
Use the same arguments with `--resume` to continue a preview.
Filtering sends uncached character replies to OpenRouter for paid marker checks.
Reinforcement learning sends each sampled reply and its history to a paid
reward judge by default. Use `dramatist reinforce --plan-only` to preview the cost in requests.

## Zero Playground

Build the React website once from the repository root with Node.js 22.12+ and npm.
Rebuild after changing the frontend.

```sh
npm --prefix web ci
npm --prefix web run build
dramatist playground
```

Open [Zero Playground](http://127.0.0.1:8766). The Python server binds to loopback
and serves the built site and streaming API. It scans `runs/zero-*/` recursively
for Olmicro exports containing `config.json`, `tokenizer.json` and
`model.safetensors`, plus locally cached Olmicro bases. It skips archived
runs without weights. Restart to rescan. Use `--runs DIR` for another runs root
or repeat `--checkpoint DIR` to add individual exports. Local weights load on
first use. Allow extra time for the first message.

Choose **Models** for one to three variants. Send the same prompt to all, or use
A, B or C to address one. Each model receives only its own prior turns. Changing
the lineup starts a fresh conversation. **History** stays in this browser.
Use **Parameters** to set temperature, presence penalty, reply length and
an optional fixed seed. Regenerate uses the current settings and the last
prompt's original recipients. Export JSON includes the model IDs, settings
and replies. Timings include model loading and network latency.

### Compare all seven Zero checkpoints

See [Serving Zero](docs/zero-serving.md) for the local MLX catalog and
private Modal setup. Run `python -m dramatist.chat.zero_weights` to check
the pinned exports offline. After deploying, `dramatist playground --modal`
routes comparisons through one private GPU worker.

### Connect an OpenAI-compatible server

Supply the API base URL, including its version prefix. For example, with
a model server running locally on port 8000, run

```sh
dramatist playground --api-base http://127.0.0.1:8000/v1
```

Alternatively set `ZERO_API_BASE` in the server environment. Set `ZERO_API_KEY`
there if the API needs a bearer token. The Python backend keeps the key and
requests `GET /models` at startup. To skip discovery, pass one or more
`--api-model MODEL_ID` flags. Add `--api-only` to omit local models. The
server must accept streaming `POST /chat/completions` with temperature,
presence penalty and max tokens. A seed is sent only when specified.

Selecting an API model sends its prompts and conversation context to that
server and may incur charges. Local MLX inference stays on the Mac.

## Chat with Base, SFT and RL

From the repository root, run `dramatist chat` and open
[the comparison UI](http://127.0.0.1:8765). Inference runs locally on Metal.
The defaults are the cached training revision of Olmicro 275M Base,
`runs/zero-repaired-sft/epoch-1` and `runs/zero-custom400-rl-300/step-300`.
The [Zero checkpoint lock](configs/rl/zero-lock.json) records the local paths,
checksums and training settings for the 400-prompt run. Weights stay local under
`runs/`. Each checkpoint pair has separate browser history.

To reopen the previous Qwen v1 chats, run

```sh
dramatist chat --rl runs/zero-repaired-rl-300/step-300
```

To reopen the original pair and its saved chats, run

```sh
dramatist chat --sft runs/zero-rebuild-sft/epoch-1 --rl runs/zero-rebuild-rl-300/step-300
```

Use `--sft PATH` and `--rl PATH` for other local SFT and merged RL checkpoints.
Use `--base PATH` to supply a local base folder or `--port PORT` to change the port.
Choose **All models** to send the same message to all three with matching sampling
settings and seed. Choose **Base**, **SFT** or **RL** to chat with one model until
you change the selection. Each model sees only the messages sent to it and its own
replies. Regenerate repeats the last turn for its original recipients.
All three use ChatML without a
system prompt. The raw Base model may continue the text or return an empty reply.
History stays in the current browser. Press Ctrl+C in the terminal to stop the server.

## Guides

| Task | Guide |
| --- | --- |
| Add a character or partner | [Character files](docs/creating-characters.md) · [Partner files](partners/default/README.md) |
| Inspect Zero and generate conversations | [Simulation and generation](docs/generation.md) |
| Review and filter a run | [Corpus filtering](docs/filtering.md) |
| Measure character fidelity | [Evaluation](docs/evaluation.md) |
| Train a checkpoint | [Full-parameter SFT](docs/training.md) · [Moving Castles LoRA on Modal](docs/training.md#moving-castles-lora) |
| Reinforce an SFT checkpoint | [Harvest prompts and run GRPO](docs/reinforcement.md) · [Zero epoch 3 rewards, splits and evaluation](docs/zero-e3.md) |
| Compare prompting and training | [Mechanistic interpretability and steering](docs/interpretability.md) |
| Benchmark or verify the MLX port | [Performance and tests](docs/performance.md) |

## Development

See the [package layout](docs/architecture.md). Run `python -m unittest -v`
on a Mac with Metal. The tests run offline. `python -m dramatist` also works
from the checkout with dependencies installed.
