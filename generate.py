"""Compatibility entry point for dramatist generate."""

from dramatist.cli.generate import main
from dramatist.common.endpoints import ROUTER
from dramatist.common.records import record_path, save
from dramatist.data.export import export
from dramatist.data.generation import Teacher, conversation
from dramatist.data.planning import CHARACTER_MODELS, PARTNER_MODELS, draw, plan

__all__ = [
    "CHARACTER_MODELS",
    "PARTNER_MODELS",
    "ROUTER",
    "Teacher",
    "conversation",
    "draw",
    "export",
    "plan",
    "record_path",
    "save",
]

if __name__ == "__main__":
    main()
