"""Optional kernels behind one call.

A backend is a function with the same signature as :func:`limence.integrate_many`.
`"numpy"` is always present and is the reference: every other backend is
measured against it, never trusted in its place.

    >>> import limence
    >>> limence.backends.available()          # doctest: +SKIP
    ['numpy', 'numba']
    >>> out = limence.integrate_many([6.0], 0.5, backend="numba")   # doctest: +SKIP
"""

from __future__ import annotations

import importlib
from importlib.util import find_spec
from typing import Protocol

import numpy as np

from ._types import RayBatch


class Backend(Protocol):
    name: str

    def __call__(self, b: np.ndarray, dt: float, D: float, lam_max: float, m: float,
                 out: RayBatch | None) -> RayBatch: ...


_REGISTRY: dict[str, object] = {}
_LAZY = {
    "numba": (".backends_numba", "numba"),
    "c": (".backends_c", None),          # needs a compiler, checked below
}


def available() -> list[str]:
    """Backend names that can be used in this environment, without importing them."""
    names = ["numpy"]
    for name, (module_name, requirement) in _LAZY.items():
        if requirement is None:               # backend decides for itself
            module = importlib.import_module(module_name, __package__)
            if getattr(module, "available", lambda: True)():
                names.append(name)
        elif find_spec(requirement) is not None:
            names.append(name)
    return names


def get(name: str):
    """Return the backend callable, importing it on first use."""
    if name == "numpy":
        from .geodesic import _integrate_many_numpy
        return _integrate_many_numpy
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name][0], __package__)
        _REGISTRY[name] = module.integrate_many
        return _REGISTRY[name]
    raise ValueError(f"unknown backend {name!r}; have {available()}")


def register(name: str, fn) -> None:
    """Add a backend, e.g. from a downstream package."""
    _REGISTRY[name] = fn
