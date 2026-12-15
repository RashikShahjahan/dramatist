"""Resolve bundled profiles by name or external profiles by directory."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text())


def config(name):
    return read_json(ROOT / "configs" / f"{name}.json")


DEFAULTS = config("defaults")
CHARACTER = ROOT / "characters" / DEFAULTS["character"]
PARTNER = ROOT / "partners" / DEFAULTS["partner"]


def resolve(group, value):
    path = Path(value)
    bundled = ROOT / group / path
    if len(path.parts) == 1 and bundled.is_dir():
        return bundled
    if not path.is_dir():
        raise ValueError(f"Unknown profile in {group}: {value}")
    return path.resolve()


def profile_args(parser, *, partner=True):
    parser.add_argument(
        "--character", default=DEFAULTS["character"], help="Character name or directory"
    )
    if partner:
        parser.add_argument(
            "--partner-profile", default=DEFAULTS["partner"], help="Partner name or directory"
        )


def hashes(folder):
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.suffix in {".json", ".md"} and path.name != "README.md"
    }


def profiles(args):
    character = resolve("characters", getattr(args, "character", CHARACTER))
    partner = resolve("partners", getattr(args, "partner_profile", PARTNER))
    return character, partner


def provenance(character, partner):
    def identifier(folder, group):
        return folder.name if folder.parent == ROOT / group else str(folder)

    return {
        "character": identifier(character, "characters"),
        "partner_profile": identifier(partner, "partners"),
        "character_sha256": hashes(character),
        "partner_sha256": hashes(partner),
    }
