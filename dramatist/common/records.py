import hashlib
import json


def digest(path):
    """Hash an input or checkpoint without reading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def record_path(output, case):
    return output / f"conversation-{case['id']:04d}.json"


def matches(saved, current):
    """Legacy plans recorded only the three character source files."""
    if "character" in saved:
        return saved == current
    from .profiles import DEFAULTS

    if (
        current["character"] != DEFAULTS["character"]
        or current["partner_profile"] != DEFAULTS["partner"]
    ):
        return False
    legacy = current.copy()
    for key in ("character", "partner_profile", "partner_sha256"):
        legacy.pop(key)
    hashes = legacy.pop("character_sha256")
    if "character_sha256" in saved:
        legacy["character_sha256"] = {k: hashes[k] for k in ("core.md", "style.md", "graph.json")}
    return saved == legacy
