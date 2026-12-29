"""Current OpenZero playground selection from the original Modal training volume."""

from dramatist.chat.zero import Export
from experiments.zero import config

APP = "dramatist-zero-step190"
ORIGINAL_APP = "dramatist-zero-original-bf16"
ORIGINAL_ID = "movingcastles/zero"
VOLUME = "dramatist-sft"
WEIGHTS = {
    "275m": "80eabc41b8a7cbc6604ddb32f5dabe4dba5747b88ac28351fa03c4e18692252f",
    "450m": "9c010625c71d531199cf2239ebdce39ded9072e8689699ae587f2a55621513ae",
    "810m": "e4002cf8bba5cb6a92fc6a2f0353a1760651823c8aba368ea4d778d1f5778397",
}


def catalog():
    parents = config("rl/zero-rl-selection")["models"]
    exports = {}
    for size, sha in WEIGHTS.items():
        parent = parents[size]
        exports[f"zero-{size}-rl-190"] = Export(
            size,
            "rl",
            "Variant B · Step 190",
            f"runs/zero-e3-380/{size}/variant-b/rl/step-190",
            sha,
        )
        exports[f"zero-{size}-sft-e3"] = Export(
            size,
            "sft",
            "Epoch 3",
            parent["path"],
            parent["model_sha256"],
        )
    return exports


def load_checkpoint(root, spec):
    """Use identical verified files for the local and Modal versions of a model."""
    from dramatist.chat.comparison import Checkpoint
    from dramatist.chat.zero import verify

    path = root / spec.path
    for filename, sha in spec.hashes().items():
        verify(path / filename, sha)
    return Checkpoint(path)


def generate_updates(request, root, models):
    """Only resolve approved IDs. Stream each comparison with fresh per-turn caches."""
    from dramatist.chat.comparison import local_updates, selection

    exports = catalog()
    selected = selection(request, exports)
    for name in selected:
        if name not in models:
            models[name] = load_checkpoint(root, exports[name])
    yield from local_updates(models, request, selected)
