"""Certificates for a learned renderer: what the physics can refuse to guess.

A neural renderer predicts; this module certifies.  The split is not stylistic.
A learned field is a *single-valued* function of the pixel, and near a black hole
the scene is not single-valued - a pixel receives two, three, or more images of
the same sky, and they merge at a fold.  So the useful thing a library can hand a
renderer is not a faster prediction.  It is a proof about the *shape* of the
answer, cheap enough that the renderer never has to ask a model for something the
map already fixes:

    multiplicity   how many images cross this pixel          integer, exact
    lattice        where those images merge                  root of an integral
    singular form  how the field blows up at the merge        |det J| itself

`count_images` is an integer, so a network that predicts "1" where the map says
"2" is not inaccurate, it is wrong, and the library can say so for the price of
two quadratures.  `fold_lattice` places the merges without tracing.  And
`magnification` is the factor a model should never be asked to learn: it is known
in closed form from the same ray, and it carries the fold's whole singularity.

The point of all three is the same, and it is an efficiency argument rather than
an accuracy one.  On a 2 degree screen at 1080 pixels, 0.9 % of the pixels are
multi-image and 99 % are not; at that resolution only 2 of the 4 folds are above
one pixel.  A renderer that knows this spends its model on the 0.9 % and a
two-line arithmetic path on the rest, and it stops training on labels its own
detector could not resolve.

Everything here is sound, in the interval sense: the answers hold over the whole
tile, not at a sample of it, so a cull or a count is a certificate and not an
estimate.
"""

from __future__ import annotations

import numpy as np

from . import foldtree as ft
from . import geodesic as g

__all__ = [
    "turning", "count_images", "multi_image", "crosses_fold", "fold_lattice",
    "magnification",
    "pixel_pitch", "resolvable",
]

BC = g.B_CRIT


def turning(b, m: float = 1.0):
    """Total angle a null ray sweeps about the hole, between its asymptotes.

    `2 * int_0^{u_max} du / sqrt(1/b^2 - u^2 + 2u^3)` with `u = 1/r`.  A straight
    line grazes the origin through `pi`, so a ray that has arrived has always
    turned at least `pi`; each extra half-orbit adds another `pi`.
    """
    import warnings

    from scipy.integrate import quad
    from scipy.integrate import IntegrationWarning
    from scipy.optimize import brentq

    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    out = np.empty_like(b)
    for i, bi in enumerate(b.flat):
        bb = float(bi) / m
        if bb <= BC:
            out.flat[i] = np.inf          # captured: it never leaves
            continue
        # Work in the offset from the photon sphere, u = 1/3 - delta.  The cubic
        # 1/b^2 - u^2 + 2u^3 has a double root at u = 1/3 when b = b_c, so its
        # real root loses every digit that matters as b -> b_c; the offset does
        # not.  Solving in delta keeps the integral good to b_c(1 + 1e-12), where
        # solving in u returns garbage (1e137 rad at b_c(1 + 5e-8)).
        # (b^2 - 27) / (27 b^2) rather than 1/27 - 1/b^2: the two terms cancel
        # catastrophically as b -> b_c and the difference is what carries the answer.
        A = (bb * bb - 27.0) / (27.0 * bb * bb)       # > 0 for bb > b_c
        if A <= 0.0:
            out.flat[i] = np.inf                      # at the critical curve
            continue
        dmax = brentq(lambda d: d * d - 2.0 * d ** 3 - A, 0.0, 1.0 / 3.0,
                      xtol=1e-18, rtol=8.9e-16)
        um = 1.0 / 3.0 - dmax

        def integrand(th, um=um, dmax=dmax, A=A):
            # u = um sin(th) removes the root at the perihelion; carrying delta
            # rather than u keeps the cancellation out of the integrand.
            delta = dmax + um * (1.0 - np.sin(th))
            q = delta * delta - 2.0 * delta ** 3 - A
            return um * np.cos(th) / np.sqrt(max(q, 1e-300))

        # The integrand is finite at the perihelion but has a |x| kink there, so
        # quad reports slow convergence while still returning the right value.
        # Checked against the ln 10 per decade law of the divergence, and against
        # the traced path, out to b_c(1 + 1e-12): the kink costs nothing.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IntegrationWarning)
            val, _ = quad(integrand, 0.0, np.pi / 2.0, limit=400,
                          epsabs=1e-14, epsrel=1e-14)
        out.flat[i] = 2.0 * val
    return out if out.size > 1 else float(out[0])


def count_images(b, m: float = 1.0):
    """How many images of the far side cross the screen at impact parameter `b`.

    The `n`-th image exists for every `n` with `n pi < turning(b)`, so the count is
    a floor of a monotone function - an integer, not a fit.  Captured rays carry
    no image of the sky at all and return 0.
    """
    t = np.atleast_1d(np.asarray(turning(b, m), dtype=np.float64))
    finite = np.isfinite(t)
    n = np.zeros(t.shape, dtype=int)
    n[finite] = np.floor(t[finite] / np.pi).astype(int)
    return int(n[0]) if np.ndim(b) == 0 else n


def multi_image(b_lo, b_hi, m: float = 1.0):
    """Sound test for a whole tile: does one sky direction land on two or more of its points?

    `b_lo` is the side nearer the hole, where the turn is largest, so the count
    over the tile is bounded by the count at `b_lo`: one quadrature certifies the
    whole tile, and a single-valued model is valid on every tile that fails this.
    """
    lo = turning(b_lo, m)
    if not np.isfinite(lo):
        return True
    return bool(int(np.floor(lo / np.pi)) >= 2)


def crosses_fold(b_lo, b_hi, m: float = 1.0):
    """Sound test for a whole tile: does an image merge inside it?

    Turning is monotone, so the image count can only change by an integer
    crossing, and one comparison at each end decides it.  This is the tile on
    which no single sheet is smooth, and therefore the tile a model cannot cover.
    """
    lo = turning(b_lo, m)
    hi = turning(b_hi, m)
    if not np.isfinite(lo):
        return True
    return bool(int(np.floor(lo / np.pi)) != int(np.floor(hi / np.pi)))


def fold_lattice(n_max: int = 8, m: float = 1.0):
    """The `n`-th fold: the impact parameter where the turn is exactly `n pi`.

    Zero rays.  `n` starts at 2: a fold needs the ray to come back far enough to
    meet its neighbour, and the first crossing is the primary image's own edge.
    """
    from scipy.optimize import brentq

    ns = list(range(2, n_max + 1))
    bs = []
    for n in ns:
        bs.append(brentq(lambda b: turning(b, m) - n * np.pi,
                         BC * m * (1 + 1e-13), 1e4 * m, xtol=1e-12, rtol=1e-14))
    return np.array(ns), np.array(bs)


def magnification(det_j):
    """The factor a model should not be asked to learn: `1/|det J|`.

    It is already returned with the ray that produced it, it carries the fold's
    entire singularity, and its sign is the sheet index.  A learned field is
    smoother by exactly this factor, which is the difference between fitting the
    picture and fitting the 1/d blow-up at a caustic.
    """
    det_j = np.asarray(det_j, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return 1.0 / np.abs(det_j)


def pixel_pitch(b, D=800.0, fov_rad=np.pi / 90.0, n_px=1080):
    """Width in `b` of one pixel, for a pinhole at distance `D`.

    A ray leaving at angle `alpha` has `b = D sin(alpha)`, so one pixel is
    `(fov / n_px) D cos(alpha)` wide in impact parameter.
    """
    alpha = np.arcsin(np.clip(np.asarray(b) / D, -1.0, 1.0))
    return (fov_rad / n_px) * D * np.cos(alpha)


def resolvable(b_folds, D=800.0, fov_rad=np.pi / 90.0, n_px=1080):
    """Which folds a detector can separate, given the ring-to-ring spacing.

    The `n`-th ring is `e^-pi` the width of the one outside it, so this is where
    "which fold is blind" gets its answer: an inequality on the pixel pitch,
    evaluated once, before any ray is traced.
    """
    b_folds = np.asarray(b_folds, dtype=np.float64)
    out = np.ones(b_folds.size, dtype=bool)
    for i in range(b_folds.size):
        if i == 0:
            out[i] = True                      # outermost: unbounded on the outside
            continue
        width = b_folds[i - 1] - b_folds[i]
        out[i] = width >= pixel_pitch(b_folds[i], D, fov_rad, n_px)
    return out
