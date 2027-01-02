"""The fold index: an acceleration structure over the ray family.

A ray tracer builds a BVH over geometry so that a ray can skip the parts of the
scene it cannot hit. This module builds the dual object: a hierarchy over *rays*,
so that a query can skip the rays that cannot be on a fold. The "bounding box" of
a node is an interval enclosure of `det J` over its span of impact parameters;
the "primitive" is one traced ray; the traversal is a bisection that only
descends where the enclosure admits a sign change.

The screen of a Schwarzschild camera is axisymmetric, so the fold set - the
locus where the map from screen to sky is singular - is a set of *rings*, and the
index degenerates to a one-dimensional hierarchy. That is worth stating plainly
rather than dressing up: in this metric there is nothing for a 2-D BVH to do. What
does not degenerate is the rest of the lifecycle:

    build    trace the grid, derive the enclosures          O(n) rays
    refit    re-trace, keep the topology                    O(n) rays
    instance reuse the index for another mass               0 rays
    query    find every fold to a tolerance                 O(k log(1/tol))

The coordinate matters more than the structure. Folds accumulate at the critical
curve `b -> b_c`, and their spacing is constant in

    u = log(b / b_c - 1)

not in `b`. Sampling uniformly in `b` therefore costs `exp(pi k)` rays to find
`k` folds while sampling uniformly in `u` costs `O(k)`; `docs/ray-tracing-pipeline.md`
has the measurement, `results/lab-04-fold-index.md` the table.

Soundness. Bisection is a certificate: a bracket with `det J` of opposite signs
at its ends contains a zero, by the intermediate value theorem. *Completeness* is
not certified by anything here. The honest statement is the sampling one: with
samples `delta` apart in `u`, every pair of folds separated by more than `2 delta`
is found, because such a pair leaves a sample between them and that sample
disagrees in sign with both neighbours. Closer pairs can hide, and the lab
measures how often they do.
"""

from __future__ import annotations

import numpy as np

from . import geodesic as g
from . import tangent as tan

__all__ = [
    "u_of_b", "b_of_u", "trace", "build", "refit", "instance", "query",
    "U_LO", "U_HI",
]

# the default screen: from b_c(1 + e^-16) out to b = 20
U_LO = -16.0
U_HI = float(np.log(20.0 / g.B_CRIT - 1.0))


def u_of_b(b, m: float = 1.0):
    """Log distance from the critical curve: u = log(b / (b_c m) - 1)."""
    return np.log(np.asarray(b, dtype=np.float64) / (g.B_CRIT * m) - 1.0)


def b_of_u(u, m: float = 1.0):
    """Inverse of `u_of_b`."""
    return g.B_CRIT * m * (1.0 + np.exp(np.asarray(u, dtype=np.float64)))


def trace(u, dt=0.25, D=800.0, m: float = 1.0, lam_max=2.0e5):
    """Trace the rays at log-offsets `u`: the only place this module spends time."""
    u = np.atleast_1d(np.asarray(u, dtype=np.float64))
    b = b_of_u(u, m)
    r = tan.ray_differential_many(b, dt=dt, D=D, m=m, lam_max=lam_max)
    return dict(u=u, b=b, detJ=r["detJ"], folds=r["folds"], steps=r["steps"],
                status=r["status"], captured=r["captured"])


def _levels(detJ):
    """Per-level interval enclosures of det J, coarsest last.

    Level 0 is one interval per adjacent sample pair; level L+1 merges pairs of
    level L. A node stores the min and max of the samples under it, which is what
    a BVH stores in a box: an over-approximation of the region it covers.
    """
    lo = [np.minimum(detJ[:-1], detJ[1:])]
    hi = [np.maximum(detJ[:-1], detJ[1:])]
    while lo[-1].size > 1:
        a_lo, a_hi = lo[-1], hi[-1]
        m = a_lo.size // 2
        lo.append(np.minimum(a_lo[:2 * m:2], a_lo[1:2 * m:2]))
        hi.append(np.maximum(a_hi[:2 * m:2], a_hi[1:2 * m:2]))
        if a_lo.size % 2:
            lo[-1] = np.append(lo[-1], a_lo[-1])
            hi[-1] = np.append(hi[-1], a_hi[-1])
    return lo, hi


def build(u_lo=U_LO, u_hi=U_HI, n=64, dt=0.25, D=800.0, m: float = 1.0):
    """Sample the screen on a uniform grid in `u` and derive the enclosures.

    `n` intervals means `n + 1` rays. The grid is uniform in `u`, which is the
    whole point: it is the coordinate in which folds are evenly spaced.
    """
    u = np.linspace(float(u_lo), float(u_hi), int(n) + 1)
    t = trace(u, dt=dt, D=D, m=m)
    lo, hi = _levels(t["detJ"])
    return dict(u=u, detJ=t["detJ"], b=t["b"], folds=t["folds"], lo=lo, hi=hi,
                u_lo=float(u_lo), u_hi=float(u_hi), n=int(n), dt=dt, D=D, m=m,
                rays=int(u.size))


def refit(tree, **kw):
    """Re-trace the same grid and rebuild the enclosures; the topology is kept.

    In one dimension this costs exactly what `build` costs, and saying so is the
    useful part: the reason a BVH refit is cheap in a renderer is that the
    *primitives* did not move, so no intersection work is repeated. Here every
    leaf is a ray, so a refit re-traces every ray. What the refit does save is the
    grid: the same `u`, the same brackets, the same answers to compare against.
    """
    args = dict(dt=tree["dt"], D=tree["D"], m=tree["m"])
    args.update(kw)
    t = trace(tree["u"], **args)
    lo, hi = _levels(t["detJ"])
    out = dict(tree)
    out.update(detJ=t["detJ"], b=t["b"], folds=t["folds"], lo=lo, hi=hi,
               rays=tree["rays"])
    return out


def instance(tree, m: float):
    """The same index, for another mass: zero rays.

    Under `x -> m x`, `lambda -> m lambda` the geodesic equation is unchanged, so
    the trajectory is the same curve in units of `m` and `det J`, being a ratio of
    angles, does not depend on `m` at all. The fold structure is therefore
    invariant, and an index built at `m = 1` answers for every mass - the argument
    a CLAS makes when it is referenced by several BLASes. The `b` values move;
    the enclosures, the topology and the brackets in `u` do not.
    """
    out = dict(tree)
    out["m"] = float(m)
    out["b"] = b_of_u(tree["u"], m)
    return out


def _brackets(detJ):
    """Indices i where samples i and i+1 straddle a zero (or hit one)."""
    s = np.sign(detJ)
    return np.flatnonzero(s[:-1] * s[1:] < 0.0)


def query(tree, tol=1e-6, budget=None):
    """Every sign change of det J in the tree's range, bisected to `tol` in u.

    Returns the zero locations in `u` and `b`, the number of rays traced by the
    *query* (the build is accounted separately), and the sampling guarantee
    `delta`, the spacing of the grid: every pair of folds further apart than
    `2 delta` is found.

    Bisection runs in lockstep over all brackets, so the whole query costs
    `ceil(log2(delta / tol))` batched calls whatever the number of folds.
    """
    u0 = tree["u"]
    d0 = tree["detJ"]
    idx = _brackets(d0)
    if idx.size == 0:
        return dict(zeros_u=np.empty(0), zeros_b=np.empty(0), traced=0,
                    brackets=0, delta=float(u0[1] - u0[0]))
    ua, ub = u0[idx].copy(), u0[idx + 1].copy()
    da, db = d0[idx].copy(), d0[idx + 1].copy()
    traced = 0
    tol = float(tol)
    while np.any(ub - ua > tol):
        live = np.flatnonzero(ub - ua > tol)
        if budget is not None and traced + live.size > budget:
            live = live[: max(budget - traced, 0)]
            if live.size == 0:
                break
        um = 0.5 * (ua[live] + ub[live])
        dm = trace(um, dt=tree["dt"], D=tree["D"], m=tree["m"])["detJ"]
        traced += live.size
        # a zero exactly on the midpoint closes the bracket from both sides
        same = np.sign(dm) == np.sign(da[live])
        ua[live] = np.where(same, um, ua[live])
        da[live] = np.where(same, dm, da[live])
        ub[live] = np.where(same, ub[live], um)
        db[live] = np.where(same, db[live], dm)
    zeros = 0.5 * (ua + ub)
    return dict(zeros_u=zeros, zeros_b=b_of_u(zeros, tree["m"]), traced=traced,
                brackets=int(idx.size), delta=float(np.mean(np.diff(u0))),
                width=float(np.max(ub - ua)))


def sweep(tree, levels=None):
    """Traversal statistics: how many nodes the enclosure lets you skip.

    This is the part a BVH is actually for, and the part that transfers to any
    dimension: a node whose interval does not contain zero cannot hold a fold, so
    the traversal stops there. The counts are reported per level, coarsest first,
    and are only as good as the enclosure: samples bound det J from below and
    above *at the samples*, not in between.
    """
    lo, hi = tree["lo"], tree["hi"]
    order = range(len(lo) - 1, -1, -1) if levels is None else levels
    rows = []
    for lev in order:
        a_lo, a_hi = lo[lev], hi[lev]
        live = np.flatnonzero((a_lo <= 0.0) & (a_hi >= 0.0))
        rows.append(dict(level=lev, nodes=int(a_lo.size), admitted=int(live.size),
                         pruned=int(a_lo.size - live.size)))
    return rows
