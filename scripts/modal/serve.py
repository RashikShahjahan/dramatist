"""Private Zero inference. Importing this module never starts a deployment."""

from pathlib import Path

import modal

from dramatist.chat.zero import APP, VOLUME

app = modal.App(APP)
weights = modal.Volume.from_name(VOLUME).with_mount_options(read_only=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install("torch==2.11.0", "transformers==5.15.1", "flash-linear-attention==0.5.2")
    .add_local_python_source("dramatist")
)
_models = {}


@app.function(
    image=image,
    volumes={"/weights": weights},
    gpu="L4",
    cpu=1,
    memory=8192,
    min_containers=0,
    max_containers=1,
    scaledown_window=30,
    timeout=300,
)
def generate(request):
    """Stream all selected variants in a single private RPC per turn."""
    from dramatist.chat.torch_inference import generate_updates

    yield from generate_updates(request, Path("/weights"), _models)
