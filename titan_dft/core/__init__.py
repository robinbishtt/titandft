"""Core functional ansatz, constraints, norms, and code generation."""

import importlib

from titan_dft.core import ansatz, config, constraints, features, norms, stability, symbolic
from titan_dft.core.ansatz import N, NAMES
from titan_dft.core.config import (
    BASIS,
    BOOTSTRAPS,
    CX,
    EXX_WEIGHT,
    GRID_LEVEL,
    HA2KCAL,
    RHO_MIN,
    RNG_SEED,
    SWITCHES,
)

__all__ = [
    "ansatz",
    "cache_densities",
    "codegen",
    "config",
    "constraints",
    "export",
    "features",
    "norms",
    "stability",
    "symbolic",
    "BASIS",
    "BOOTSTRAPS",
    "CX",
    "EXX_WEIGHT",
    "GRID_LEVEL",
    "HA2KCAL",
    "N",
    "NAMES",
    "RHO_MIN",
    "RNG_SEED",
    "SWITCHES",
]

_LAZY_SUBMODULES = {"cache_densities", "codegen", "export"}


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
