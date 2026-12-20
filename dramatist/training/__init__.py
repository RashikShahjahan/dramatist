"""Keep data preparation and the CUDA trainer independent of MLX."""

from importlib import import_module

from .dataset import encode
from .reference import BASE, REVISION
from .schedule import lr_factor

__all__ = ["BASE", "REVISION", "encode", "lr_factor", "make_update", "pack_loss", "prepare_model"]


def __getattr__(name):
    modules = {"make_update": "optimizer", "pack_loss": "loss", "prepare_model": "trainer"}
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f".{modules[name]}", __name__), name)
