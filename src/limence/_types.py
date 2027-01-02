"""Return types for the public functions.

Typing only: nothing here is instantiated at runtime. The package returns plain
dicts (see docs/design.md section 3); these declarations exist so editors, mypy
and users know which keys a dict carries and what dtype each array has.
"""

from __future__ import annotations

from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

# status codes for integrate_many(), one int8 per ray
ESCAPED = 0
CAPTURED = 1
TRUNCATED = 2

STATUS_NAMES: dict[int, str] = {
    ESCAPED: "escaped",
    CAPTURED: "captured",
    TRUNCATED: "truncated",
}


class Ray(TypedDict):
    """One traced ray, as returned by the scalar integrators."""

    x: NDArray[np.float64]        # (3,) final position
    v: NDArray[np.float64]        # (3,) final velocity
    b: float                      # impact parameter
    steps: int
    lam: float                    # affine parameter consumed
    h: float                      # conserved |x cross v|
    E: float                      # conserved sqrt(|v|^2 - 2M h^2 / r^3)
    r: float                      # final radius
    status: Literal["escaped", "captured", "unfinished"]
    trace: NDArray[np.float64]    # (n_records, 3) or empty


class RayBatch(TypedDict):
    """A traced bundle, struct-of-arrays. Every field has leading dimension n."""

    x: NDArray[np.float64]        # (n, 3)
    v: NDArray[np.float64]        # (n, 3)
    h: NDArray[np.float64]        # (n,)
    E: NDArray[np.float64]        # (n,)
    steps: NDArray[np.int32]      # (n,)
    lam: NDArray[np.float64]      # (n,)
    status: NDArray[np.int8]      # (n,) values in STATUS_NAMES
