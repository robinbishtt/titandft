"""Command-line entry points for benchmark builds and evaluation runs."""

import importlib

__all__ = ["build", "run_benchmark"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
