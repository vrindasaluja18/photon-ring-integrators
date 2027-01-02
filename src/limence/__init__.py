"""limence: fold thresholds for lensed images.

Named for the Latin *limen*, a threshold - the place where one image becomes two,
and below which a fold is sub-liminal: real, unobservable, and therefore not a
training target.

Null geodesics, ray differentials and fold counts.

A ray tracer near a black hole computes one map, screen angle -> sky angle.
This package computes that map, its derivative, and where the derivative is
singular.

Units are G = c = M = 1 throughout: horizon r = 2, photon sphere r = 3,
critical impact parameter b_c = 3*sqrt(3).

The core needs only numpy. The modules that need scipy (``injectivity`` and
``shape``) are imported on first access, so ``import limence`` stays cheap:

    >>> import limence
    >>> round(float(limence.B_CRIT), 6)
    5.196152
    >>> limence.integrate_many([6.0, 20.0], dt=0.5)["steps"].tolist()
    [3209, 3205]

Return values are plain dicts; see :mod:`limence._types` for their keys and dtypes.
"""

from __future__ import annotations

import importlib

from . import backends, foldtree, geodesic, io, sheets, tangent
from ._types import CAPTURED, ESCAPED, STATUS_NAMES, TRUNCATED
from .geodesic import (
    B_CRIT,
    M,
    R_HORIZON,
    R_PHOTON,
    accel,
    conserved,
    critical_impact_parameter,
    deflection,
    initial_conditions,
    initial_conditions_pinhole,
    integrate_from,
    integrate_many,
    integrate_reference,
    integrate_rk4,
    integrate_verlet,
    integrate_yoshida,
    phase_space_volume,
    path,
    propagate,
    winding,
)
from .tangent import lyapunov_qr, ray_differential, ray_differential_many

from ._version import __version__  # noqa: E402  (single source of truth)

__all__ = [
    "M", "R_HORIZON", "R_PHOTON", "B_CRIT",
    "ESCAPED", "CAPTURED", "TRUNCATED", "STATUS_NAMES",
    "initial_conditions", "initial_conditions_pinhole", "conserved", "accel",
    "integrate_rk4", "integrate_verlet", "integrate_yoshida", "integrate_reference",
    "integrate_from", "integrate_many", "propagate", "phase_space_volume",
    "deflection", "critical_impact_parameter", "path", "winding",
    "ray_differential", "ray_differential_many", "lyapunov_qr",
    "audit", "sky_map", "sample_b",
    "polyhedron_properties", "hull_properties", "obb_properties",
    "u_of_b", "b_of_u", "sheet_labels", "collision_split",
    "geodesic", "tangent", "injectivity", "shape", "backends", "io",
    "foldtree", "sheets",
    "__version__",
]

from .foldtree import b_of_u, u_of_b
from .sheets import collision_split, sheet_labels

# name -> (module, attribute, or None for the module itself)
_LAZY = {
    "injectivity": ("injectivity", None),
    "shape": ("shape", None),
    "audit": ("injectivity", "audit"),
    "sky_map": ("injectivity", "sky_map"),
    "sample_b": ("injectivity", "sample_b"),
    "polyhedron_properties": ("shape", "polyhedron_properties"),
    "hull_properties": ("shape", "hull_properties"),
    "obb_properties": ("shape", "obb_properties"),
}


def __getattr__(name: str):
    if name in _LAZY:
        module_name, attribute = _LAZY[name]
        module = importlib.import_module(f".{module_name}", __name__)
        globals()[module_name] = module
        value = module if attribute is None else getattr(module, attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
