# Serving Zero in the playground

The [playground](http://127.0.0.1:8766) starts with the epoch-three 275M,
450M and 810M SFTs. Choose **Models** to add original Zero 8B or compare
it with any SFT. **Compare all four** enables the full lineup. Each model
sees its own conversation. Browser history remains local.

## Local SFTs

With the MLX and Modal extras installed, build the website and start the server.

```sh
npm --prefix web ci
npm --prefix web run build
dramatist playground
```

If the SFTs are missing, download the [public exports](https://huggingface.co/Rashik24/dramatist-zero-sft-epoch3)
into the expected local layout. The revision below pins the three original exports.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from dramatist.chat.selected import catalog
from dramatist.chat.zero import verify

for spec in catalog().values():
    if spec.stage != "sft":
        continue
    root = Path(snapshot_download("Rashik24/dramatist-zero-sft-epoch3",
        revision="53bfbd4d824e29dbdd593f63ae2c657cc47b720a",
        allow_patterns=[spec.size + "/*"])) / spec.size
    for file, digest in spec.hashes().items():
        verify(root / file, digest)
    dest = Path(spec.path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(root, target_is_directory=True)
```

Keep the Hub cache while using these links. The default server uses MLX
on the Mac for the SFTs. A custom `--runs` or `--checkpoint` selection
limits local discovery to SFTs.

## Private Modal workers

Original Zero runs on demand on one L40S in the private
`dramatist-zero-original-bf16` app. It uses the [audited snapshot](../experiments/zero/original_snapshot.json),
chat template, unquantized BF16 and RoPE theta 1,000,000 from the
[Petri-Bloom comparison](zero-audit.md). The first reply may take a minute
while the weights load. The worker scales to zero after 60 idle seconds.
Only sending a message to original Zero invokes it.

With `dramatist playground --modal`, the SFTs also run on Modal. The
existing private `dramatist-zero-step190` app serves the three SFT IDs
on one L4 using the read-only `dramatist-sft` volume and scales to zero
after 30 idle seconds. Both workers require Modal authentication. Each
addressed worker can incur GPU charges. Neither exposes a public HTTP endpoint.

To deploy the workers from the repository root with Modal 1.7.1 installed,
run the corresponding command.

```sh
modal deploy -m scripts.modal.serve_original
modal deploy -m scripts.modal.serve
```

The archived research catalog and historical checkpoint backups are unchanged.
The model picker exposes only the three SFTs and original Zero by default.
