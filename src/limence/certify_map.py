"""Certificates for a scalar map - the domain-independent half of `limence.certify`.

A predictor is a map `p: query -> answer`. Part of what it is asked to predict is
not a property of the scene at all; it is a property of the map, and it is
computable before any model exists:

    1 count          how many branches / preimages (an integer)
    2 critical set   where that count changes
    3 order          how the branches separate there (the local exponent)
    4 observability  whether the branches are above the sampling scale
    5 transport      the Jacobian weight, per branch

Nothing in this module knows about physics, cameras or black holes. It takes
callables. `limence.certify` is instance #1 of it; `lab/lab09_two_instances.py` runs
instance #2, a grazing-angle surface, through the same functions.

Two mechanisms change a count, and they are not the same thing:

    folding target     the map itself has a critical point - a turning point,
                       where two branches are born or die together (order 2)
    periodic target    the map's value crosses a multiple of a period, so a new
                       branch opens with no critical point at all (order 1)

The black hole has the second (the sky wraps; the count is a floor of the
turning angle). A grazing surface has the first. Both are bracketed roots of a
callable, so both are cheap, and the certificate has to say which one it is
because it decides whether the count is a floor or a square-root branch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "critical_points",
    "branch_count",
    "local_order",
    "observability",
    "Fold",
]


@dataclass(frozen=True)
class Fold:
    """One place where the branch count changes."""

    x: float               # parameter value at the fold
    value: float           # map value there
    order: float           # local exponent: |g(x) - g(x_k)| ~ |x - x_k|^order
    kind: str              # "turning" (critical point) or "level" (period wrap)
    curvature: float = 0.0  # g''(x_k) for a turning point


def critical_points(dg, lo, hi, n: int = 8001):
    """Roots of `dg` on `[lo, hi]` by sign change on a grid, refined by brentq.

    `dg` is the derivative of the map, so these are exactly the turning points.
    """
    xs = np.linspace(lo, hi, n)
    vals = np.asarray(dg(xs), dtype=float)
    roots = []
    for i in range(xs.size - 1):
        a, b = vals[i], vals[i + 1]
        if a == 0.0:                       # a root landed on a grid node
            roots.append(float(xs[i]))
        elif a * b < 0.0:
            roots.append(brentq(dg, xs[i], xs[i + 1], xtol=1e-14, rtol=1e-14))
    return np.asarray(roots)


def branch_count(g, value: float, crits, lo: float, hi: float) -> int:
    """How many branches of `g` pass through `value`.

    Between consecutive critical points `g` is monotone, so a branch exists iff
    the value lies in that piece's range. Exact, and it does not care whether the
    critical points were found by sign change or supplied in closed form.
    """
    crits = np.asarray(crits, dtype=float)
    edges = np.concatenate(([lo], crits, [hi]))
    count = 0
    for a, b in zip(edges[:-1], edges[1:]):
        ga, gb = float(g(a)), float(g(b))
        if min(ga, gb) <= value <= max(ga, gb):
            count += 1
    # At a critical value the two adjacent pieces meet at one point, so the two
    # branches share a preimage and the number of distinct preimages is one less.
    tol = 1e-9 * max(1.0, abs(value))
    merged = sum(1 for c in crits if abs(float(g(c)) - value) <= tol)
    return count - merged


def local_order(g, x0: float, span: float = 1e-2, n: int = 9) -> float:
    """Exponent `p` with `|g(x) - g(x0)| ~ |x - x0|^p`, fitted on both sides."""
    deltas = np.logspace(np.log10(span) - 3, np.log10(span), n)
    g0 = float(g(x0))
    xs, ys = [], []
    for sgn in (+1.0, -1.0):
        for d in deltas:
            v = abs(float(g(x0 + sgn * d)) - g0)
            if v > 0.0 and np.isfinite(v):
                xs.append(d)
                ys.append(v)
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def observability(separation, pitch) -> tuple[bool, float]:
    """Is a branch separation above the sampling scale?  (inequality, not a fit)

    Returns `(visible, margin)`, where `margin` is how many samples the
    separation spans. Below 1 the feature cannot be labelled by any sampler at
    that pitch, so it must leave the target space rather than become a hard case.
    """
    sep = np.asarray(separation, dtype=float)
    margin = sep / float(pitch)
    return bool(np.all(margin >= 1.0)), float(np.min(margin))
