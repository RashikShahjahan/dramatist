# Chat and playground

For local inference install `uv pip install -e '.[mlx]'` on an Apple Silicon Mac.

## OpenZero Playground

The [public OpenZero Space](https://huggingface.co/spaces/Rashik24/OpenZero-Playground)
shows recorded conversations and includes a BF16 notebook for custom prompts.
For live inference in the local playground, build the React website once
from the repository root with Node.js 22.12+ and npm.
Rebuild after changing the frontend.

```sh
npm --prefix web ci
npm --prefix web run build
dramatist playground
```

Visit [OpenZero Playground](http://127.0.0.1:8766). The Python server binds to loopback
and serves the built site and streaming API. New chats start with the three
epoch-three OpenZero SFTs from `runs/zero-three-size-lora/{275m,450m,810m}/epoch-3`.
Local SFTs load on first use. See [Serving OpenZero](zero-serving.md) for downloads
and private Modal deployment. For custom local SFTs use `--runs DIR` or
`--checkpoint DIR`. These override the standard lineup.

Open **Models** to add original Zero 8B, compare any size against it or show
all four. Original Zero uses the private BF16 Modal deployment and incurs GPU
charges when addressed. Install the Modal extra for that option. Send the
same prompt to all or address A, B, C or D. Each model receives only its own
prior turns. Changing the lineup starts a fresh conversation. **History** stays in this browser.
Use **Parameters** to set temperature, presence penalty, reply length and
an optional fixed seed. Regenerate uses the current settings and the last
prompt's original recipients. Export JSON includes the model IDs, settings
and replies. Timings include model loading and network latency.

Use `dramatist playground --modal` to run the SFTs on the private Modal
worker as well. Saved chats with retired models remain stored in the browser.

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

## Legacy local comparison command

From the repository root, run `dramatist chat` and open
[the comparison UI](http://127.0.0.1:8765). Inference runs locally on Metal.
The defaults are the cached training revision of Olmicro 275M Base,
`runs/zero-repaired-sft/epoch-1` and `runs/zero-custom400-rl-300/step-300`.
The [Zero checkpoint lock](../experiments/zero/rl/zero-lock.json) records the local paths,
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
