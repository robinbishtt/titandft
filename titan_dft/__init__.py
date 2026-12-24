"""TITAN DFT: certified semilocal meta-GGA functional and benchmark toolkit."""

import importlib

__version__ = "1.0.0"

__all__ = ["core", "data", "evaluation", "fitting", "scripts"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
