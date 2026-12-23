"""Discover complete local Olmicro exports without loading their weights."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from dramatist.training.reference import MODELS as BASE_SIZES
from dramatist.training.reference import model_reference

SIZES = {640: "275M", 768: "450M", 1024: "810M", 1280: "1.4B", 1536: "2.7B"}
FILES = ("config.json", "model.safetensors", "tokenizer.json")


@dataclass(frozen=True)
class Variant:
    path: Path | None
    stage: str
    size: str
    label: str
    source: str = "Local MLX"

    @property
    def id(self):
        key = str(self.path.resolve()) if self.path else f"{self.source}/{self.label}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def describe(self):
        return {
            "id": self.id,
            "stage": self.stage,
            "size": self.size,
            "label": self.label,
            "source": self.source,
        }


def variant(path, stage=None, label=None):
    for name in FILES:
        if not (path / name).is_file():
            raise ValueError(f"Missing {path / name}")
    cfg = json.loads((path / "config.json").read_text())
    if not isinstance(cfg, dict) or cfg.get("model_type") != "olmicro":
        raise ValueError(f"Expected an Olmicro checkpoint in {path}")
    size = SIZES.get(cfg.get("hidden_size"), "Olmicro")
    if not stage:
        stage = "rl" if "rl" in path.parts or path.name.startswith("step-") else "sft"
    if not label:
        label = "/".join(path.parts[-3:])
    return Variant(path, stage, size, label)


def cached_bases():
    from huggingface_hub import snapshot_download

    for size in BASE_SIZES:
        repo, revision = model_reference(size)
        try:
            path = Path(
                snapshot_download(
                    repo, revision=revision, local_files_only=True, allow_patterns=list(FILES)
                )
            )
            yield variant(path, "base", f"Olmicro {size.upper()}")
        except (OSError, ValueError):
            continue


def discover(runs, extra):
    """Explicit paths must work. Ignore incomplete or unrelated training outputs."""
    entries = {}
    for path in extra:
        item = variant(path)
        entries[item.id] = item
    for weights in sorted(runs.glob("zero-*/**/model.safetensors")):
        try:
            item = variant(weights.parent, label=str(weights.parent.relative_to(runs)))
        except (OSError, ValueError):
            continue
        entries.setdefault(item.id, item)
    for item in cached_bases():
        entries.setdefault(item.id, item)
    return entries
