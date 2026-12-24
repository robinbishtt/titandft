"""Sanity gates, error decomposition, and ablation evaluation."""

import importlib

__all__ = ["ablation", "error_decomposition", "fast_gate", "sanity_gate"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
