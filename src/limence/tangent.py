"""Ray differentials and the tangent propagator.

Two objects live here, both about *derivatives of the map* rather than positions:

1. `ray_differential` — the renderer's object. Propagate the 2x2 map from images
   plane angles (theta_x, theta_y) to directions on the sky sphere. Its determinant
   is the pixel footprint scaling: |det J| = 1 / magnification, and a sign change is
   a fold crossing (a caustic). This is Igehy's ray differential, applied to a
   curved spacetime.

2. `lyapunov_qr` — the dynamical-systems object, borrowed from teerthsharma/caustic:
   the cocycle of flow Jacobians along a ray, kept separable by Benettin QR. It
   returns mean log growth rates per direction, and `sum(log|R_ii|) = log|det|`,
   which is the cross-check on object 1 that finite differences could not give us.

The distinction that matters (caustic/experiments/fold_collision.py in that repo):
`det J -> 0` detects a *crease*. A map can be locally invertible everywhere and
still be many-to-one — the photon ring is a covering map with n sheets, and its
Jacobians are all perfectly conditioned. So a fold detector sees the shadow edge
and is blind to the ring.
"""

from __future__ import annotations

import numpy as np

from . import geodesic as g
from ._types import CAPTURED, ESCAPED, TRUNCATED

__all__ = ["ray_differential", "ray_differential_many", "lyapunov_qr"]


def _accel_jacobian(x, h, m: float = 1.0):
    """d/dx of  a(x) = -3 m h^2 x / r^5  ->  3x3."""
    r = np.linalg.norm(x)
    return -3.0 * m * h * h * (np.eye(3) / r**5 - 5.0 * np.outer(x, x) / r**7)


def _rhs(x, v, h, dX, dV, m: float = 1.0):
    """State + k tangent columns, for the augmented RK4.

    The force  a = -3 m h^2 x / r^5  depends on h = |x cross v|, and h depends on
    the initial conditions, so the linearisation needs the delta-h term:

        dh     = ((x cross v) . (x cross dv)) / h
        da/dh  = -6 m h x / r^5

    Omitting it makes the tangent map disagree with finite differences by percent
    -level amounts near the hole. It is the first trap in this file.
    """
    A = _accel_jacobian(x, h, m) @ dX
    L = np.cross(x, v)
    # delta-h needs both terms: delta-L = delta-x cross v + x cross delta-v
    if h <= 0:
        dh = np.zeros(dV.shape[1])
    else:
        dh = (dX.T @ np.cross(v, L) + dV.T @ np.cross(L, x)) / h
    dh_force = (-6.0 * m * h / np.linalg.norm(x) ** 5) * x
    return (v, g.accel(x, h, m), dV, A + np.outer(dh_force, dh))


def _rk4_aug(x, v, dX, dV, h, dt, m: float = 1.0):
    kx1, kv1, kX1, kV1 = _rhs(x, v, h, dX, dV, m)
    x2, v2, X2, V2 = x + 0.5 * dt * kx1, v + 0.5 * dt * kv1, dX + 0.5 * dt * kX1, dV + 0.5 * dt * kV1
    kx2, kv2, kX2, kV2 = _rhs(x2, v2, h, X2, V2, m)
    x3, v3, X3, V3 = x + 0.5 * dt * kx2, v + 0.5 * dt * kv2, dX + 0.5 * dt * kX2, dV + 0.5 * dt * kV2
    kx3, kv3, kX3, kV3 = _rhs(x3, v3, h, X3, V3, m)
    x4, v4, X4, V4 = x + dt * kx3, v + dt * kv3, dX + dt * kX3, dV + dt * kV3
    kx4, kv4, kX4, kV4 = _rhs(x4, v4, h, X4, V4, m)

    x = x + dt / 6.0 * (kx1 + 2 * kx2 + 2 * kx3 + kx4)
    v = v + dt / 6.0 * (kv1 + 2 * kv2 + 2 * kv3 + kv4)
    dX = dX + dt / 6.0 * (kX1 + 2 * kX2 + 2 * kX3 + kX4)
    dV = dV + dt / 6.0 * (kV1 + 2 * kV2 + 2 * kV3 + kV4)
    return x, v, dX, dV


def _sky_basis(v_final):
    """Two orthonormal vectors spanning the plane perpendicular to a direction."""
    n = v_final / np.linalg.norm(v_final)
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n, tmp)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(tmp, n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)   # right-handed (e1 x e2 = n): free space gives W = +I
    return e1, e2


def ray_differential(b, dt=0.25, D=800.0, lam_max=2.0e5, m: float = 1.0):
    """Propagate one ray plus the two screen tangents.

    Returns det J (footprint area ratio on the sky sphere), the 2x2 matrix, the
    number of sign flips of det J along the path (fold crossings), and the
    per-step log|det| trace for plotting.
    """
    x, v = g.initial_conditions(b, D)

    # screen tangents: move the direction, not the origin (pinhole camera)
    dX = np.zeros((3, 2))
    dV = np.column_stack([np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])])

    h0, _ = g.conserved(x, v, m)
    lam, n = 0.0, 0
    fold = 0
    prev_det = None
    trace = []
    while not (np.linalg.norm(x) < g.R_HORIZON or
               (np.linalg.norm(x) > D and np.dot(x, v) > 0.0)) and lam < lam_max:
        x, v, dX, dV = _rk4_aug(x, v, dX, dV, h0, dt, m)
        lam += dt
        n += 1

        e1, e2 = _sky_basis(v)
        W = np.array([[np.dot(dV[:, 0], e1), np.dot(dV[:, 1], e1)],
                      [np.dot(dV[:, 0], e2), np.dot(dV[:, 1], e2)]])
        det = float(np.linalg.det(W))
        if prev_det is not None and det * prev_det < 0.0:
            fold += 1
        prev_det = det
        trace.append((lam, det))

    e1, e2 = _sky_basis(v)
    W = np.array([[np.dot(dV[:, 0], e1), np.dot(dV[:, 1], e1)],
                  [np.dot(dV[:, 0], e2), np.dot(dV[:, 1], e2)]])
    det = float(np.linalg.det(W))
    return dict(b=b, detJ=det, W=W, folds=fold, steps=n, lam=lam,
                captured=np.linalg.norm(x) < g.R_HORIZON,
                trace=np.array(trace))


def lyapunov_qr(b, dt=0.25, D=800.0, lam_max=2.0e5, m: float = 1.0, n_vec=4):
    """Benettin QR along one ray, in the planar (x, y, vx, vy) section.

    Returns the mean log growth rates h_i with det = exp(sum h_i * lam) available
    separately, plus the number of directions that died (log|R_ii| clamped),
    which is the marker this package borrows for a fold crossing.
    """
    x, v = g.initial_conditions(b, D)
    h0, _ = g.conserved(x, v, m)

    idx = [0, 1, 3, 4]
    Q = np.zeros((6, n_vec))
    for k, j in enumerate(idx):
        Q[j, k] = 1.0

    acc = np.zeros(n_vec)
    died = 0
    lam, n = 0.0, 0
    floor = 1e-300
    while not (np.linalg.norm(x) < g.R_HORIZON or
               (np.linalg.norm(x) > D and np.dot(x, v) > 0.0)) and lam < lam_max:
        dX, dV = Q[:3, :], Q[3:, :]
        x, v, dX, dV = _rk4_aug(x, v, dX, dV, h0, dt, m)
        Q = np.vstack([dX, dV])
        Q, R = np.linalg.qr(Q)
        d = np.abs(np.diag(R))
        died += int(np.sum(d < 1e-12))
        acc += np.log(np.maximum(d, floor))
        lam += dt
        n += 1

    return dict(b=b, exponents=acc / max(lam, 1e-12), sum_log=float(np.sum(acc)),
                died=died, steps=n, lam=lam)


# ------------------------------------------------------------ batched kernel
def _cross_rows(a, b):
    """`np.cross` for (n,3) rows, without numpy's moveaxis machinery.

    Same three products and the same two subtractions as numpy's own 3-vector
    formula, so the values are identical; numpy's generic path costs 4x more
    because it transposes the axes of both operands first.
    """
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _det_rows(W):
    """`np.linalg.det` for a stack of 2x2 matrices: the closed form, no LU."""
    return W[:, 0, 0] * W[:, 1, 1] - W[:, 0, 1] * W[:, 1, 0]


def _sky_basis_rows(v):
    """`_sky_basis` for a stack of directions, same branch rule per row."""
    nrm = np.linalg.norm(v, axis=1, keepdims=True)
    n = v / nrm
    tmp = np.zeros_like(n)
    tmp[:, 2] = 1.0
    tmp[np.abs(n[:, 2]) > 0.9] = (0.0, 1.0, 0.0)
    e1 = _cross_rows(tmp, n)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = _cross_rows(n, e1)
    return e1, e2


def _screen_jacobian_rows(dV, e1, e2):
    """2x2 map from the two screen tangents to the (e1, e2) sky basis."""
    W = np.empty((dV.shape[0], 2, 2))
    W[:, 0, 0] = np.sum(dV[:, :, 0] * e1, axis=1)
    W[:, 0, 1] = np.sum(dV[:, :, 1] * e1, axis=1)
    W[:, 1, 0] = np.sum(dV[:, :, 0] * e2, axis=1)
    W[:, 1, 1] = np.sum(dV[:, :, 1] * e2, axis=1)
    return W


def _contract3(a, B):
    """(n,3) . (n,3,k) -> (n,k): the transpose of a tangent column stack."""
    return (a[:, 0:1] * B[:, 0, :] + a[:, 1:2] * B[:, 1, :] + a[:, 2:3] * B[:, 2, :])


def _tangent_rhs_rows(x, v, h, dX, dV, m: float = 1.0):
    """Row-wise `_rhs`: the tangent part only, since x and v step elsewhere.

    `A @ dX` is evaluated as `c * (dX/r^5 - 5 x (x . dX)/r^7)` rather than by
    forming the 3x3 `A` first. Same algebra, but it keeps the per-step working
    set at (n,3,2) instead of allocating an (n,3,3) matrix four times per step.
    """
    r = np.linalg.norm(x, axis=1)
    r5 = g._pow(r, 5)
    r7 = g._pow(r, 7)
    c = (-3.0 * m) * (h * h)
    L = _cross_rows(x, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        dh = (_contract3(_cross_rows(v, L), dX) + _contract3(_cross_rows(L, x), dV)) / h[:, None]
    dh = np.where(h[:, None] > 0.0, dh, 0.0)
    dh_force = (-6.0 * m * h / r5)[:, None] * x
    xd = _contract3(x, dX)
    return (c[:, None, None] * (dX / r5[:, None, None]
                                - 5.0 * x[:, :, None] * (xd / r7[:, None])[:, None, :])
            + dh_force[:, :, None] * dh[:, None, :])


def ray_differential_many(b, dt=0.25, D=800.0, lam_max=2.0e5, m: float = 1.0):
    """`ray_differential` for a bundle: the same equations, one row per ray.

    The scalar version costs ~2.4 s per ray because a near-critical ray takes
    ~6 400 steps and each step pays numpy's small-array overhead four times
    over. That is fine for one ray and impossible for a scan, and a scan is what
    a fold detector does. Here the loop is over *steps* instead of over rays, so
    the per-step cost is amortised across the whole bundle and rays that finish
    early are compacted out exactly as in `integrate_many`.

    Returns a struct-of-arrays: `detJ` (n,), `W` (n,2,2), `folds` (n,),
    `steps` (n,), `lam` (n,), `status` (n,) and `captured` (n,). `folds` counts
    sign changes of det J *along the ray*, as in the scalar function; `detJ` is
    the value at the sky.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    b_arr = np.atleast_1d(np.asarray(b, dtype=np.float64))
    n = b_arr.size

    x = np.zeros((n, 3))
    v = np.zeros((n, 3))
    x[:, 0] = -D
    x[:, 1] = b_arr
    v[:, 0] = 1.0
    dX = np.zeros((n, 3, 2))
    dV = np.zeros((n, 3, 2))
    dV[:, 1, 0] = 1.0
    dV[:, 2, 1] = 1.0

    h = g._norm(_cross_rows(x, v))
    steps = np.zeros(n, dtype=np.int64)
    lam = np.zeros(n)
    folds = np.zeros(n, dtype=np.int64)
    det = np.zeros(n)
    prev = np.zeros(n)
    seen = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    elapsed = 0.0

    while elapsed < lam_max:
        ia = np.flatnonzero(active)
        if ia.size == 0:
            break
        xa, va, ha, Xa, Va = x[ia], v[ia], h[ia], dX[ia], dV[ia]

        k1v = g._accel_rows(xa, ha, m)
        k1V = _tangent_rhs_rows(xa, va, ha, Xa, Va, m)
        x2, v2 = xa + 0.5 * dt * va, va + 0.5 * dt * k1v
        X2, V2 = Xa + 0.5 * dt * Va, Va + 0.5 * dt * k1V
        k2v = g._accel_rows(x2, ha, m)
        k2V = _tangent_rhs_rows(x2, v2, ha, X2, V2, m)
        x3, v3 = xa + 0.5 * dt * v2, va + 0.5 * dt * k2v
        X3, V3 = Xa + 0.5 * dt * V2, Va + 0.5 * dt * k2V
        k3v = g._accel_rows(x3, ha, m)
        k3V = _tangent_rhs_rows(x3, v3, ha, X3, V3, m)
        x4, v4 = xa + dt * v3, va + dt * k3v
        X4, V4 = Xa + dt * V3, Va + dt * k3V
        k4v = g._accel_rows(x4, ha, m)
        k4V = _tangent_rhs_rows(x4, v4, ha, X4, V4, m)

        x[ia] = xa + dt / 6.0 * (va + 2 * v2 + 2 * v3 + v4)
        v[ia] = va + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        dX[ia] = Xa + dt / 6.0 * (Va + 2 * V2 + 2 * V3 + V4)
        dV[ia] = Va + dt / 6.0 * (k1V + 2 * k2V + 2 * k3V + k4V)
        elapsed += dt
        steps[ia] += 1
        lam[ia] += dt

        e1, e2 = _sky_basis_rows(v[ia])
        d = _det_rows(_screen_jacobian_rows(dV[ia], e1, e2))
        folds[ia] += np.where(seen[ia], (d * prev[ia]) < 0.0, False)
        prev[ia] = d
        seen[ia] = True

        r = g._norm(x[ia])
        done = (r < g.R_HORIZON) | ((r > D) & (np.sum(x[ia] * v[ia], axis=1) > 0.0))
        active[ia[done]] = False

    ia = np.flatnonzero(seen)
    W = _screen_jacobian_rows(dV, *_sky_basis_rows(v))
    det[ia] = _det_rows(W[ia])

    r = g._norm(x)
    captured = r < g.R_HORIZON
    status = np.full(n, TRUNCATED, dtype=np.int8)
    status[captured] = CAPTURED
    status[(r > 0.9 * D) & (np.sum(x * v, axis=1) > 0.0) & ~captured] = ESCAPED
    return dict(detJ=det, W=W, folds=folds, steps=steps, lam=lam, status=status,
                captured=captured)
