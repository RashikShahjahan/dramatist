"""Compatibility entry point for dramatist simulate."""

from dramatist.cli.simulate import main
from dramatist.simulation.character import CharacterSimulator, Config

__all__ = ["CharacterSimulator", "Config"]

if __name__ == "__main__":
    main()
