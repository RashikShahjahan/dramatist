"""Private step-190 playground worker. No checkpoint staging or public endpoint."""

from pathlib import Path

import modal

from dramatist.chat.selected import APP, VOLUME
from scripts.modal.reinforce import inference_image

app = modal.App(APP)
weights = modal.Volume.from_name(VOLUME).with_mount_options(read_only=True)
image = (
    inference_image(modal)
    .add_local_dir("dramatist", "/code/dramatist", ignore=lambda p: p.suffix != ".py")
    .add_local_dir("configs", "/code/configs", ignore=lambda p: p.suffix != ".json")
    .add_local_file("experiments/zero/__init__.py", "/code/experiments/zero/__init__.py")
    .add_local_file(
        "experiments/zero/rl/zero-rl-selection.json",
        "/code/experiments/zero/rl/zero-rl-selection.json",
    )
)
_models = {}


@app.function(
    image=image,
    volumes={"/outputs": weights},
    gpu="L4",
    cpu=1,
    memory=8192,
    min_containers=0,
    max_containers=1,
    scaledown_window=30,
    timeout=300,
    serialized=True,
)
def generate(request):
    """Stream all selected variants in a single private RPC per turn."""
    import mlx.core as mx

    from dramatist.chat.selected import generate_updates
    from dramatist.rl import modal_scan

    if not _models:
        mx.set_cache_limit(512 * 2**20)
        modal_scan.install()
    yield from generate_updates(request, Path("/outputs"), _models)
