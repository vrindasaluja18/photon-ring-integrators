"""Sheet labels: which image of the sky a ray belongs to.

The audit in :mod:`limence.injectivity` asks whether two screen samples land in the
same texel. It cannot say whether that is a *defect* (two neighbours crushed into
one texel) or a *feature* (one sky point seen down two different images). The
answer is the sheet index, and the sheet index is a counting problem: walk the
screen from the outside in and count the folds you cross.

    sheet(b) = #{ u' > u(b) : det J(u') = 0 }

So the label is only as good as the fold detection that produces it, which is the
whole argument of `docs/ray-tracing-pipeline.md`: sample the screen uniformly in
`b` and you will miss folds, and every ray inside a missed fold carries the wrong
sheet number. The labels here are honest integers *given* the fold list; producing
that list is :mod:`limence.foldtree`'s job.

The sign of `det J` is not the sheet. Two rays can sit on the same side of a fold
and still be different images - that is exactly the case a fold detector is blind
to, and the reason this module exists.
"""

from __future__ import annotations

import numpy as np

__all__ = ["sheet_labels", "collision_split", "sky_angle", "sheet_index", "preimages"]


def sheet_labels(detJ, b=None):
    """Sheet index per ray, for rays ordered by increasing impact parameter.

    `detJ` must be the determinant at the sky for each ray, in ascending `b`
    order. The outermost ray is sheet 0 (the primary image); every fold crossed
    on the way in adds one.

    `b` is accepted for readability at the call site and is not used: the order of
    the array is the contract.
    """
    detJ = np.asarray(detJ, dtype=np.float64)
    if detJ.ndim != 1:
        raise ValueError("sheet_labels() wants a 1-D array of det J values")
    if detJ.size == 0:
        return np.zeros(0, dtype=int)
    s = np.sign(detJ)
    flip = (s[1:] * s[:-1]) < 0.0
    return np.concatenate([np.cumsum(flip[::-1])[::-1], np.zeros(1, dtype=int)])


def collision_split(dirs, sheet, texels, near=1):
    """Collisions per texel size, split by whether the pair is on one sheet.

    `near` is how many samples apart still counts as "adjacent" (the contrast
    test): a pair closer than that *must* stay resolved, and a collision there is
    lost resolution. A pair further apart that collides is a candidate multiple
    image - and it is a real one only if the two rays are on different sheets.
    """
    from scipy.spatial import cKDTree

    dirs = np.asarray(dirs, dtype=np.float64)
    sheet = np.asarray(sheet)
    tree = cKDTree(dirs)
    rows = []
    for tx in np.asarray(texels, dtype=np.float64):
        pairs = sorted(tree.query_pairs(r=2.0 * np.sin(0.5 * tx)))
        adj = [(i, j) for i, j in pairs if abs(i - j) <= near]
        far = [(i, j) for i, j in pairs if abs(i - j) > near]
        adj_same = sum(1 for i, j in adj if sheet[i] == sheet[j])
        far_same = sum(1 for i, j in far if sheet[i] == sheet[j])
        rows.append(dict(texel=float(tx),
                         adjacent=len(adj), adjacent_same_sheet=adj_same,
                         adjacent_diff_sheet=len(adj) - adj_same,
                         far=len(far), far_same_sheet=far_same,
                         far_diff_sheet=len(far) - far_same))
    return rows

# ------------------------------------------------------------------ the map, forward
def sky_angle(b, D=800.0, m: float = 1.0):
    """Where the ray at screen radius `b` ends up, as an angle from the optical axis.

    A pinhole ray leaves at screen angle `arcsin(b/D)` and is deflected by
    `turning(b) - pi`, so it arrives at `arcsin(b/D) - (turning(b) - pi)`; negative
    means it crossed the axis. This rises monotonically in `b` - the deflection
    falls faster than the screen angle grows - which is why the number of images of
    a sky direction is a floor rather than a fit.

    Measured from the camera at `D`, so the screen-angle term is not zero; dropping
    it is worth `b/D`, about `0.0175 rad` at the edge of a `b = 14` screen.
    """
    from . import certify

    b = np.asarray(b, dtype=np.float64)
    return np.arcsin(np.clip(b / D, -1.0, 1.0)) - (certify.turning(b, m) - np.pi)


def sheet_index(b, m: float = 1.0):
    """Which image of the sky the ray at `b` belongs to. 0 is the primary.

    This is `count_images(b) - 1`, so it is an integer from one quadrature, with no
    fold search and no ray differential: it stays exact where the differential
    saturates (see `lab/lab10_sheets.py`).
    """
    from . import certify

    b = np.asarray(b, dtype=np.float64)
    return (np.floor(certify.turning(b, m) / np.pi) - 1).astype(int)


def preimages(beta, b_hi=14.0, D=800.0, m: float = 1.0, b_lo=None):
    """Every screen radius that sees the sky direction `beta` (radians from the axis).

    `sky_angle(b)` is the angle a ray ends on, signed in its own half-plane, so it is
    negative once the ray has crossed the axis. A direction `beta` off the axis is
    reached when that angle is `+beta` (the image sits on the target's own azimuth) or
    `-beta` (it sits on the opposite one), each modulo a full turn:

        sky_angle(b) = +- beta  (mod 2 pi).

    `sky_angle` rises monotonically, so every level in that set gives exactly one
    preimage and the count is a floor of the angle swept, not a fit. It grows without
    bound as `b_lo` approaches the critical curve - the fold accumulation.

    Returns `(b, sheet, same_side)`: the screen radii in increasing order, the sheet
    index of each (0 is the outermost, i.e. the primary image), and whether it sits
    on the target's azimuth (`True`) or the opposite one (`False`).
    """
    from scipy.optimize import brentq

    from . import geodesic as g

    beta = abs(float(beta))
    if b_lo is None:
        # 1e-9 is where the certificate still places a fold to better than 1e-6 rad;
        # closer in, the preimage is located to whatever `turning` can resolve.
        b_lo = g.B_CRIT * (1.0 + 1e-9)
    s_lo = float(sky_angle(b_lo, D, m))          # innermost: the most negative
    s_hi = float(sky_angle(b_hi, D, m))          # outermost
    found = []
    for target, same in ((beta, True), (-beta, False)):
        j0 = int(np.ceil((s_lo - target) / (2.0 * np.pi)))
        j1 = int(np.floor((s_hi - target) / (2.0 * np.pi)))
        for j in range(j0, j1 + 1):
            level = target + 2.0 * np.pi * j
            root = brentq(lambda x: float(sky_angle(x, D, m)) - level,
                          b_lo, b_hi, xtol=1e-12, rtol=8.9e-16)
            found.append((root, same))
    found.sort()
    b = np.array([f[0] for f in found])
    same_side = np.array([f[1] for f in found])
    sheet = np.arange(len(b) - 1, -1, -1)
    return b, sheet, same_side
