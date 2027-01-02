"""The injectivity audit: does the lens resolve the sky, or crush it?

Borrowed design (teerthsharma/caustic, experiments/fold_collision.py): the question
is not "is det J small" but "do two things that must stay distinct land on the same
place". That question needs pairs, and it needs controls.

    contrast    screen-neighbours. These must NOT collide: if they do, the lens has
                compressed below the sampling scale and the image is lossy there.
    paraphrase  screen-far samples that land on the same sky point. These SHOULD
                collide: they are multiple images of one source (the sheets of the
                covering), which is correct compression, not a defect.

Both are measured with no ground truth. The comparison is scale free: everything
is a ratio between a sky separation and the screen separation that produced it, so
geometric sampling near b_c does not distort the verdict.

    compression_i = |sky_i+1 - sky_i| / |screen_i+1 - screen_i|       (= 1 in a vacuum)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import geodesic as g

__all__ = ["sky_map", "sample_b", "audit"]

RESOLVED = 0.1  # a pixel pair survives if the lens compresses it less than 10x


def sample_b(n=200, b_hi=14.0, mode="linear"):
    """Where to sample the screen.

    `linear` samples the impact parameter uniformly: fine for the contrast test,
    useless for the ring, which lives in an exponentially thin band above b_c.
    `log` samples b - b_c geometrically, which is where the extra sheets are.
    """
    if mode == "linear":
        return np.linspace(1.002 * g.B_CRIT, b_hi, n)
    if mode == "log":
        return g.B_CRIT + np.geomspace(2e-3, b_hi - g.B_CRIT, n)
    raise ValueError(mode)


def sky_map(bs, dt=0.5, D=800.0, m: float = 1.0):
    """Screen positions -> unit directions on the sky. Captured rays are dropped."""
    dirs, kept, screen = [], [], []
    for b in bs:
        theta = np.arcsin(min(b / D, 1.0))
        r = g.integrate_from(*g.initial_conditions_pinhole(theta, D), dt=dt, m=m, D=D)
        if r["status"] == "captured":
            continue
        v = r["v"]
        dirs.append(v / np.linalg.norm(v))
        kept.append(float(b))
        screen.append(float(theta))
    return np.array(dirs), np.array(kept), np.array(screen)


def audit(n=160, b_hi=14.0, dt=0.5, D=800.0, mode="linear", m: float = 1.0,
          texels=None):
    """Collision audit as a function of the source resolution.

    The answer depends on one modelling choice, so it is measured against it
    rather than hidden: `texels[i]` is the angular size of one element of the sky
    (a texture pixel). Two rays collide when they land in the same texel.

        adjacent  -> resolution lost: two screen pixels fell into one texel
        far apart -> multiple image: one texel seen down two different sheets
    """
    if texels is None:
        texels = np.geomspace(1e-7, 1e-2, 24)
    texels = np.asarray(texels, dtype=float)

    bs = sample_b(n, b_hi=b_hi, mode=mode)
    dirs, bs_kept, screen = sky_map(bs, dt=dt, D=D, m=m)
    chord = np.linalg.norm(np.diff(dirs, axis=0), axis=1)
    sky_sep = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    dscreen = np.diff(screen)
    compression = sky_sep / dscreen

    resolved, adjacent, far, maxmult = [], [], [], []
    for tx in texels:
        adj = int(np.sum(sky_sep < tx))
        pairs = sorted(cKDTree(dirs).query_pairs(r=2.0 * np.sin(0.5 * tx)))
        multi = np.ones(len(dirs), dtype=int)
        f = 0
        for i, j in pairs:
            multi[i] += 1
            multi[j] += 1
            if abs(i - j) > 1:
                f += 1
        adjacent.append(adj)
        far.append(f)
        maxmult.append(int(multi.max()))
        resolved.append(1.0 - adj / max(len(sky_sep), 1))

    return dict(bs=bs_kept, screen=screen, dirs=dirs, sky_sep=sky_sep,
                compression=compression, texels=texels,
                resolved_fraction=np.array(resolved),
                adjacent_collisions=np.array(adjacent),
                far_collisions=np.array(far),
                max_multiplicity=np.array(maxmult),
                min_compression=float(np.min(compression)),
                median_compression=float(np.median(compression)))
