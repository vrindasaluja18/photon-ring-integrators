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

__all__ = ["sheet_labels", "collision_split"]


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
