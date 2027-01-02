"""A numba backend for :func:`limence.integrate_many`.

Compiled once per (dtype, order) with `parallel=True` and `fastmath=False`. The
per-ray arithmetic is the same sequence of IEEE operations as the numpy kernel;
the only expected difference is the last bit of `r**5`, where numba calls libm
`pow` and numpy's `npy_pow` takes its own integer-exponent path (~5% of
evaluations). Over ~1600 steps that grows to O(1e-9) in the final state, so the
conformance test for this backend is a tolerance, not a hash - see
tests/test_backends.py.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._types import CAPTURED, ESCAPED, TRUNCATED

name = "numba"


@njit(cache=True, parallel=True, fastmath=False, nogil=True)
def _trace(bs, dt, D, lam_max, m, x, v, h, E, steps, lam, status):  # pragma: no cover
    r_h = 2.0 * m
    for i in prange(bs.shape[0]):
        b = bs[i]
        x0, x1, x2 = -D, b, 0.0
        v0, v1, v2 = 1.0, 0.0, 0.0
        # h = |x cross v|, same expression order as geodesic._norm(np.cross(x, v))
        c0 = x1 * v2 - x2 * v1
        c1 = x2 * v0 - x0 * v2
        c2 = x0 * v1 - x1 * v0
        hh = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        r0 = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        E[i] = (v0 * v0 + v1 * v1 + v2 * v2) - 2.0 * m * hh * hh / np.power(r0, 3.0)
        h[i] = hh

        n, elapsed = 0, 0.0
        while elapsed < lam_max:
            r = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
            c = ((-3.0 * m) * hh) * hh
            r5 = np.power(r, 5.0)
            a0, a1, a2 = (c * x0) / r5, (c * x1) / r5, (c * x2) / r5

            k2x0, k2x1, k2x2 = x0 + 0.5 * dt * v0, x1 + 0.5 * dt * v1, x2 + 0.5 * dt * v2
            k2v0, k2v1, k2v2 = v0 + 0.5 * dt * a0, v1 + 0.5 * dt * a1, v2 + 0.5 * dt * a2
            r = np.sqrt(k2x0 * k2x0 + k2x1 * k2x1 + k2x2 * k2x2)
            r5 = np.power(r, 5.0)
            b0, b1, b2 = (c * k2x0) / r5, (c * k2x1) / r5, (c * k2x2) / r5

            k3x0, k3x1, k3x2 = x0 + 0.5 * dt * k2v0, x1 + 0.5 * dt * k2v1, x2 + 0.5 * dt * k2v2
            k3v0, k3v1, k3v2 = v0 + 0.5 * dt * b0, v1 + 0.5 * dt * b1, v2 + 0.5 * dt * b2
            r = np.sqrt(k3x0 * k3x0 + k3x1 * k3x1 + k3x2 * k3x2)
            r5 = np.power(r, 5.0)
            d0, d1, d2 = (c * k3x0) / r5, (c * k3x1) / r5, (c * k3x2) / r5

            k4x0, k4x1, k4x2 = x0 + dt * k3v0, x1 + dt * k3v1, x2 + dt * k3v2
            k4v0, k4v1, k4v2 = v0 + dt * d0, v1 + dt * d1, v2 + dt * d2
            r = np.sqrt(k4x0 * k4x0 + k4x1 * k4x1 + k4x2 * k4x2)
            r5 = np.power(r, 5.0)
            e0, e1, e2 = (c * k4x0) / r5, (c * k4x1) / r5, (c * k4x2) / r5

            x0 = x0 + dt / 6.0 * (v0 + 2 * k2v0 + 2 * k3v0 + k4v0)
            x1 = x1 + dt / 6.0 * (v1 + 2 * k2v1 + 2 * k3v1 + k4v1)
            x2 = x2 + dt / 6.0 * (v2 + 2 * k2v2 + 2 * k3v2 + k4v2)
            v0 = v0 + dt / 6.0 * (a0 + 2 * b0 + 2 * d0 + e0)
            v1 = v1 + dt / 6.0 * (a1 + 2 * b1 + 2 * d1 + e1)
            v2 = v2 + dt / 6.0 * (a2 + 2 * b2 + 2 * d2 + e2)

            elapsed += dt
            n += 1
            r = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
            if r < r_h:
                status[i] = CAPTURED
                break
            if r > D and (x0 * v0 + x1 * v1 + x2 * v2) > 0.0:
                status[i] = ESCAPED
                break

        x[i, 0], x[i, 1], x[i, 2] = x0, x1, x2
        v[i, 0], v[i, 1], v[i, 2] = v0, v1, v2
        steps[i] = n
        lam[i] = n * dt


def integrate_many(b, dt, D=800.0, lam_max=2.0e5, m=1.0, out=None):
    """Same contract as :func:`limence.integrate_many`; see that docstring."""
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    b_arr = np.atleast_1d(np.asarray(b, dtype=np.float64))
    n = b_arr.size
    if out is None:
        out = {
            "x": np.empty((n, 3), dtype=np.float64),
            "v": np.empty((n, 3), dtype=np.float64),
            "h": np.empty(n, dtype=np.float64),
            "E": np.empty(n, dtype=np.float64),
            "steps": np.zeros(n, dtype=np.int32),
            "lam": np.zeros(n, dtype=np.float64),
            "status": np.zeros(n, dtype=np.int8),
        }
    if out["x"].shape != (n, 3) or out["v"].shape != (n, 3) or out["h"].shape != (n,):
        raise ValueError(f"out arrays do not match a batch of {n} rays")
    out["status"][:] = TRUNCATED
    _trace(np.ascontiguousarray(b_arr), float(dt), float(D), float(lam_max), float(m),
           out["x"], out["v"], out["h"], out["E"], out["steps"], out["lam"], out["status"])
    return out
