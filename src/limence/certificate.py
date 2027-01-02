"""Certificates as data, for any map - not just a black hole.

The five questions in :mod:`limence.certify_map` are about a callable, not a scene.
This module gives them a container so a whole screen can be computed, stored, audited
and tested:

    Map          a callable, optionally with its exact Jacobian
    Certificate  one row per query point: det J, sheet, count, margin, status
    Audit        the decidable questions over a Certificate, all counted from it

Two rules the data structure enforces rather than documents:

    an answer that was not computable is -1, and -1 is never a legal answer, so a
    count of 0 or a sheet of 0 always means what it says.

    status is OK only where the map is finite; sheet is -1 elsewhere, so `sheet >= 0`
    is exactly the set of rows the certificate stands behind.

The sweep contract: :func:`certify_sweep` takes query points ordered along a 1-D
family - a ray across the screen, a radial line, a parameter sweep. The sheet index is
the number of times det J changes sign between the point and the start of the sweep,
which is only meaningful along an ordered family. For a 2-D screen call it once per
sweep; :func:`certify_field` gives det J per pixel and refuses to invent a sheet index,
because without an ordering there is not one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import certify_map as cm

__all__ = [
    "STATUS_OK", "STATUS_UNDEFINED", "STATUS_NAMES",
    "Map", "Certificate", "Audit",
    "jacobian", "fold_points", "certify_sweep", "certify_field", "audit",
]

STATUS_OK = 0
STATUS_UNDEFINED = 1
STATUS_NAMES = {STATUS_OK: "ok", STATUS_UNDEFINED: "undefined"}


@dataclass(frozen=True, eq=False)
class Map:
    """A map to certify over a 1-D family (dim=1) or a 2-D screen (dim=2).

    `f` takes an (n, dim) array and returns (n,) for dim == 1 or (n, 2) for dim == 2,
    vectorised. `jac` is the exact derivative (1-D) or the 2x2 Jacobian (2-D) and is
    optional: without it the derivative is taken by central differences, with the
    step chosen by measurement rather than by a constant.
    """

    f: Callable[[np.ndarray], np.ndarray]
    lo: float
    hi: float
    dim: int = 1
    jac: Callable[[np.ndarray], np.ndarray] | None = None
    name: str = "map"

    def __post_init__(self):
        if self.dim not in (1, 2):
            raise ValueError("Map.dim must be 1 or 2")
        if not self.hi > self.lo:
            raise ValueError("Map needs hi > lo")


def _evaluate(f, pts) -> np.ndarray:
    out = np.asarray(f(np.atleast_2d(np.asarray(pts, dtype=np.float64))), dtype=np.float64)
    return out.ravel() if out.ndim == 1 else out


def _difference_step(g, x0: float, rel: float = 1e-5) -> float:
    """Central-difference step from the two error terms, both measured.

    Truncation goes like h^2 |f3| / 6 and roundoff like eps |f| / h; their sum is
    minimised at h = (eps |f| / |f3|) ** (1/3). Both factors are estimated from the
    map at hand, so the step adapts to the scale of the function instead of being a
    constant that is right for one of them.
    """
    scale = max(abs(x0), 1.0)
    h = rel * scale
    f0 = float(g(x0))
    fp = float(g(x0 + h))
    fm = float(g(x0 - h))
    f3 = (fp - 2.0 * f0 + fm) / h ** 3
    eps = np.finfo(float).eps
    if not np.isfinite(f3) or f3 == 0.0:
        return float(np.clip(scale * eps ** (1.0 / 3.0), 1e-12 * scale, h))
    h_opt = (eps * max(abs(f0), 1e-300) / abs(f3)) ** (1.0 / 3.0)
    return float(np.clip(h_opt, 1e-12 * scale, h))


def jacobian(m: Map, xs: np.ndarray) -> np.ndarray:
    """det J at each query point: the derivative (1-D) or the 2-D determinant."""
    if m.dim == 1:
        xs = np.atleast_1d(np.asarray(xs, dtype=np.float64))
        if m.jac is not None:
            return np.asarray(m.jac(xs.reshape(-1, 1)), dtype=np.float64).ravel()
        def scalar(v):
            return float(_evaluate(m.f, [[v]])[0])

        out = np.empty(xs.size)
        for i, x in enumerate(xs):
            h = _difference_step(scalar, float(x))
            out[i] = (scalar(x + h) - scalar(x - h)) / (2.0 * h)
        return out

    pts = np.atleast_2d(np.asarray(xs, dtype=np.float64))
    if m.jac is not None:
        return np.linalg.det(np.asarray(m.jac(pts), dtype=np.float64).reshape(-1, 2, 2))
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        jm = np.empty((2, 2))
        for d in range(2):
            def along(v, p=p, d=d):
                q = np.array(p, dtype=np.float64)
                q[d] = v
                return np.ravel(_evaluate(m.f, [q]))

            h = _difference_step(lambda v, along=along, d=d: float(along(v)[d]),
                                 float(p[d]))
            jm[:, d] = (along(p[d] + h) - along(p[d] - h)) / (2.0 * h)
        out[i] = np.linalg.det(jm)
    return out


def fold_points(m: Map, xs: np.ndarray | None = None, n: int = 4001) -> np.ndarray:
    """Parameter values where det J changes sign, refined by bisection."""
    if m.dim != 1:
        raise ValueError("fold_points is a 1-D sweep; a 2-D screen has a fold curve")
    if xs is None:
        xs = np.linspace(m.lo, m.hi, n)
    xs = np.asarray(xs, dtype=np.float64)
    d = jacobian(m, xs)
    keep = np.isfinite(d)
    xs, d = xs[keep], d[keep]
    # A zero of det J is a fold only if the sign changes across it. A map that is
    # singular over a whole interval has no fold at all - it has no inverse anywhere,
    # which is a different failure and is reported as `singular`, not as a fold.
    filled = np.sign(d)
    for i in range(1, filled.size):
        if filled[i] == 0.0:
            filled[i] = filled[i - 1]
    out = []
    for i in range(len(xs) - 1):
        if filled[i] * filled[i + 1] < 0.0:
            a, b, fa = float(xs[i]), float(xs[i + 1]), float(d[i])
            for _ in range(100):
                mid = 0.5 * (a + b)
                if jacobian(m, np.array([mid]))[0] * fa > 0.0:
                    a = mid
                else:
                    b = mid
                if b - a <= 1e-15 * max(1.0, abs(mid)):
                    break
            out.append(0.5 * (a + b))
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Certificate:
    """One row per query point: arrays, so the whole screen can be sliced and stored."""

    x: np.ndarray
    det_j: np.ndarray
    sheet: np.ndarray
    count: np.ndarray
    margin: np.ndarray
    status: np.ndarray
    folds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pitch: float | None = None
    name: str = "map"

    def __post_init__(self):
        n = len(np.asarray(self.x))
        for f in ("det_j", "sheet", "count", "margin", "status"):
            arr = np.asarray(getattr(self, f))
            if arr.shape != (n,):
                raise ValueError(f"{f} has shape {arr.shape}, expected ({n},)")
        ok = np.asarray(self.status) == STATUS_OK
        undef = np.asarray(self.status) == STATUS_UNDEFINED
        if np.any(~(ok | undef)):
            raise ValueError("status must be STATUS_OK or STATUS_UNDEFINED")
        if not np.all(np.isfinite(np.asarray(self.det_j)[ok])):
            raise ValueError("det_j must be finite where status is ok")
        if np.any(np.asarray(self.det_j)[undef] != 0.0):
            raise ValueError("det_j must be 0 where status is undefined")
        if np.any(np.asarray(self.sheet)[ok] < 0):
            raise ValueError("sheet must be >= 0 where status is ok")
        if np.any(np.asarray(self.sheet)[undef] != -1):
            raise ValueError("sheet must be -1 where status is undefined")
        c = np.asarray(self.count)
        if np.any((c != -1) & (c < 1)):
            raise ValueError("count must be -1 (unresolved) or >= 1")
        if np.any(np.asarray(self.margin)[ok] < 0.0):
            raise ValueError("margin must be >= 0 where status is ok")

    @property
    def ok(self) -> np.ndarray:
        return np.asarray(self.status) == STATUS_OK

    @property
    def blind(self) -> np.ndarray:
        """Rows whose branch separation is below one sample."""
        margin = np.asarray(self.margin)
        return self.ok & np.isfinite(margin) & (margin < 1.0)

    @property
    def multi_valued(self) -> np.ndarray:
        """Rows on a sheet other than the primary."""
        return self.ok & (np.asarray(self.sheet) > 0)

    @property
    def singular(self) -> np.ndarray:
        """Rows where the map is not locally invertible: det J is zero to roundoff.

        This is a different failure from a fold. A fold is a point where two branches
        meet and the map is still countable; a row that is singular over a whole
        interval has a continuum of preimages, so no count exists and no parameter is
        identifiable there. The threshold is relative to the largest |det J| on the
        certificate, so it is a statement about this map, not a magic constant.
        """
        d = np.abs(np.asarray(self.det_j))
        ok = self.ok
        if not ok.any():
            return np.zeros(len(self), dtype=bool)
        scale = float(d[ok].max())
        if scale == 0.0:
            return ok.copy()
        return ok & (d <= 1e-12 * scale)

    def __len__(self) -> int:
        return len(self.x)


@dataclass(frozen=True, eq=False)
class Audit:
    """The decidable questions over a Certificate. Every field is counted from it."""

    n: int
    n_ok: int
    n_undefined: int
    n_count_unresolved: int
    multi_valued_fraction: float
    max_sheet: int
    sheets: tuple[int, ...]
    n_blind: int
    n_singular: int
    worst_margin: float
    folds: tuple[float, ...]
    name: str = "map"

    def __str__(self) -> str:
        wm = "n/a" if not np.isfinite(self.worst_margin) else f"{self.worst_margin:.4g}"
        return (f"{self.name}: {self.n} rows, {self.n_ok} certified, "
                f"{self.n_undefined} undefined; multi-valued {self.multi_valued_fraction:.4f}, "
                f"max sheet {self.max_sheet}, {self.n_blind} blind, {self.n_singular} singular, "
                f"worst margin {wm}, "
                f"{self.n_count_unresolved} counts unresolved, {len(self.folds)} folds")



def branch_separation(m: Map, xs: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Distance, in the query domain, from each row to the nearest *other* preimage.

    Two branches that produce the same value are only distinguishable if they are
    further apart than the sampling scale, so this is the quantity the blindness
    inequality needs. Neighbouring samples are not it: their separation measures the
    slope, not the branch structure.
    """
    from scipy.optimize import brentq

    f = lambda t: float(_evaluate(m.f, [[t]]).ravel()[0])
    edges = np.concatenate(([m.lo], np.asarray(folds, dtype=float), [m.hi]))
    pieces = list(zip(edges[:-1], edges[1:]))
    out = np.full(xs.size, np.inf)
    for i, x in enumerate(xs):
        v = f(x)
        for a, b in pieces:
            if a <= x <= b:
                continue
            fa, fb = f(a), f(b)
            if min(fa, fb) <= v <= max(fa, fb) and not (fa == fb == v):
                root = brentq(lambda t: f(t) - v, a, b, xtol=1e-13, rtol=8.9e-16)
                out[i] = min(out[i], abs(root - x))
    return out


def certify_sweep(m: Map, xs: np.ndarray, value: float | None = None,
                  pitch: float | None = None) -> Certificate:
    """Certify an ordered 1-D family of query points.

    `value` is the map value whose preimages are counted; without it every count is -1
    (unresolved) rather than a guess. `pitch` is the sampling scale in the units of the
    map output, used for the blindness inequality.
    """
    xs = np.atleast_1d(np.asarray(xs, dtype=np.float64))
    det = jacobian(m, xs)
    finite = np.isfinite(det)
    status = np.where(finite, STATUS_OK, STATUS_UNDEFINED).astype(np.int8)

    # A fold that lands exactly on a sample makes det J zero there, and a raw sign
    # change test would miss it on both sides. Forward-fill the zeros first.
    sign = np.sign(det)
    filled = sign.copy()
    for i in range(1, filled.size):
        if filled[i] == 0.0:
            filled[i] = filled[i - 1]
    flips = (filled[1:] * filled[:-1]) < 0.0
    # sheet[i] is the number of folds strictly before i, so the first row is sheet 0
    sheet = np.concatenate([[0], np.cumsum(flips)]).astype(np.int32)
    sheet[~finite] = -1

    count = np.full(xs.size, -1, dtype=np.int32)
    if value is not None:
        crits = fold_points(m, xs)
        total = cm.branch_count(lambda t: float(_evaluate(m.f, [[t]]).ravel()[0]),
                                float(value), crits, m.lo, m.hi)
        # A finite count is a claim of local invertibility. Where det J vanishes the
        # map has a continuum of preimages, so the count is not an integer at all and
        # the row stays unresolved rather than borrowing the global count.
        scale = float(np.abs(det[finite]).max()) if finite.any() else 0.0
        singular = finite & (np.abs(det) <= 1e-12 * scale) if scale > 0 else finite
        count[finite & ~singular] = max(int(total), 1)

    folds = fold_points(m, xs)
    margin = np.full(xs.size, np.nan)
    if pitch is not None:
        sep = branch_separation(m, xs, folds)
        margin = np.where(np.isfinite(sep), sep / float(pitch), np.nan)
        # At a fold the two branches meet, so their separation is exactly zero; the
        # search above cannot see it because the preimage is the row itself.
        scale = float(np.abs(det[finite]).max()) if finite.any() else 0.0
        if scale > 0.0:
            margin[np.abs(det) <= 1e-12 * scale] = 0.0
        margin[~finite] = np.nan

    return Certificate(x=xs, det_j=np.where(finite, det, 0.0), sheet=sheet, count=count,
                       margin=margin, status=status, folds=folds,
                       pitch=pitch, name=m.name)


def certify_field(m: Map, pts: np.ndarray) -> Certificate:
    """det J per pixel of a 2-D screen. No sheet index: a 2-D screen has no ordering."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    det = jacobian(m, pts)
    finite = np.isfinite(det)
    n = len(pts)
    return Certificate(
        x=pts,
        det_j=np.where(finite, det, 0.0),
        sheet=np.where(finite, 0, -1).astype(np.int32),
        count=np.full(n, -1, dtype=np.int32),
        margin=np.full(n, np.nan),
        status=np.where(finite, STATUS_OK, STATUS_UNDEFINED).astype(np.int8),
        name=m.name,
    )


def audit(cert: Certificate) -> Audit:
    """Summarise a Certificate. Counts only; nothing is re-evaluated."""
    ok = cert.ok
    sheet_ok = np.asarray(cert.sheet)[ok]
    margin_ok = np.asarray(cert.margin)[ok]
    finite_margin = margin_ok[np.isfinite(margin_ok)]
    n_ok = int(ok.sum())
    return Audit(
        n=len(cert),
        n_ok=n_ok,
        n_undefined=int((np.asarray(cert.status) == STATUS_UNDEFINED).sum()),
        n_count_unresolved=int((np.asarray(cert.count) == -1).sum()),
        multi_valued_fraction=float((sheet_ok > 0).sum() / n_ok) if n_ok else 0.0,
        max_sheet=int(sheet_ok.max()) if sheet_ok.size else 0,
        sheets=tuple(int(s) for s in np.unique(sheet_ok)),
        n_blind=int(cert.blind.sum()),
        n_singular=int(cert.singular.sum()),
        worst_margin=float(finite_margin.min()) if finite_margin.size else float("nan"),
        folds=tuple(float(v) for v in np.asarray(cert.folds)),
        name=cert.name,
    )
