"""How light loses its energy on the way out, in one number.

A photon climbing out of a Schwarzschild well is not absorbed and not scattered:
the conserved quantity is `E_inf = -p . d_t`, and a static observer at `r` measures

    E_local = E_inf / sqrt(1 - 2M/r)          (u_obs = (1-2M/r)^-1/2 d_t)

so a photon *emitted* at `r` with local energy `E_local` arrives with

    g = E_inf / E_local = sqrt(1 - 2M/r) <= 1

`g` is 1 far away, `sqrt(1/3) = 0.577` at the photon sphere, and 0 at the horizon.
Because `I_nu / nu^3` is invariant along the ray (Liouville), the surface
brightness a distant observer sees scales as `g^4`, not as `g`: the fourth power is
why the inner edge of a disc is bright and the plunging region is not.

Nothing here is numerical - it is the closed form - which is the point: the
redshift is a property of the metric, not of the integrator.
"""

from __future__ import annotations

import numpy as np

__all__ = ["redshift_factor", "observed_flux", "local_energy", "temperature"]


def redshift_factor(r, m: float = 1.0):
    """`g = sqrt(1 - 2m/r)`: energy arriving at infinity per unit emitted energy."""
    r = np.asarray(r, dtype=float)
    g = np.sqrt(np.clip(1.0 - 2.0 * m / r, 0.0, None))
    return float(g) if g.ndim == 0 else g


def observed_flux(g):
    """`g^4`: surface brightness at infinity per unit emitted (Liouville)."""
    g = np.asarray(g, dtype=float)
    f = g ** 4
    return float(f) if f.ndim == 0 else f


def local_energy(r, e_inf: float = 1.0, m: float = 1.0):
    """What a static observer at `r` measures for a photon of energy `e_inf` at infinity."""
    return e_inf / redshift_factor(r, m)


def temperature(r, t_emit: float = 6500.0, m: float = 1.0):
    """A blackbody emitted at `r` at `t_emit` arrives as a blackbody at `g * t_emit`."""
    return t_emit * redshift_factor(r, m)
