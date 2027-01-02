"""Null geodesics in Schwarzschild spacetime, three ways.

Units: G = c = 1, M = 1.  Therefore

    horizon            r_h  = 2
    photon sphere      r_ph = 3
    critical impact b_c  = 3*sqrt(3) = 5.19615...

Cartesian form (exactly equivalent to the orbit equation u'' + u = 3M u^2 and
free of coordinate singularities):

        x'' = -3 M h^2 x / r^5 ,        h = | x  x  v |   (conserved)

The two conserved quantities are

        h   = | x x v |                      angular momentum
        E^2 = |v|^2 - 2 M h^2 / r^3          energy  (1 for a ray from infinity)

Both are computed here so drift can be *measured* rather than assumed.
"""

from __future__ import annotations

import numpy as np

from ._types import CAPTURED, ESCAPED, TRUNCATED

__all__ = [
    "M", "R_HORIZON", "R_PHOTON", "B_CRIT",
    "initial_conditions", "initial_conditions_pinhole", "conserved", "accel",
    "integrate_rk4", "integrate_verlet", "integrate_yoshida", "integrate_reference",
    "integrate_from", "integrate_many",
    "deflection", "critical_impact_parameter", "propagate", "phase_space_volume",
    "path", "winding",
]

M = 1.0
R_HORIZON = 2.0 * M
R_PHOTON = 3.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M


def _norm(a):
    """Euclidean norm over the last axis.

    np.linalg.norm on a (3,) vector and on a (n,3) row differ by 1 ulp in about
    10% of cases, which is enough to break bitwise agreement between the scalar
    and batched kernels once the dynamics amplify it. Both go through this.
    """
    return np.sqrt(np.sum(a * a, axis=-1))


def _pow(r, e):
    """r**e through the ufunc, so the scalar and row-wise kernels agree bitwise.

    `np.float64 ** 5` (scalar pow) and `np.power(array, 5)` disagree by 1 ulp in
    about 5% of cases; a library cannot have two spellings of its own force law.
    """
    return np.power(r, float(e))


# ---------------------------------------------------------------- initial data
def initial_conditions(b: float, D: float = 800.0):
    """Ray starting at x = (-D, b, 0) moving in +x, i.e. impact parameter b."""
    x0 = np.array([-D, b, 0.0])
    v0 = np.array([1.0, 0.0, 0.0])
    return x0, v0


def initial_conditions_pinhole(theta: float, D: float = 800.0):
    """Pinhole camera at (-D, 0, 0) looking along +x, ray at screen angle theta.

    Impact parameter b = D sin(theta). Distinct screen angles give distinct
    directions even with no mass, which the orthographic camera does not.
    """
    x0 = np.array([-D, 0.0, 0.0])
    v0 = np.array([np.cos(theta), np.sin(theta), 0.0])
    return x0, v0


def conserved(x, v, m: float = M):
    h = _norm(np.cross(x, v))
    r = _norm(x)
    e2 = float(np.dot(v, v)) - 2.0 * m * h * h / _pow(r, 3)
    return h, np.sqrt(max(e2, 0.0))


def accel(x, h, m: float = M):
    """x'' = -3 m h^2 x / r^5   (exact for null geodesics)."""
    r = _norm(x)
    return -3.0 * m * h * h * x / _pow(r, 5)


def potential(x, h, m: float = M):
    """V with -dV/dx = accel:  V = -(3/4) m h^2 / r^4."""
    return -0.75 * m * h * h / _norm(x) ** 4


# ------------------------------------------------------------------ integrators
def _stop(x, v, D, r_stop):
    r = _norm(x)
    return r < r_stop or (r > D and np.dot(x, v) > 0.0)


def integrate_rk4(b, dt, D=800.0, lam_max=2.0e5, record_every=0, m: float = M):
    """Classic fixed-step RK4 on (x, v).  Not symplectic."""
    x, v = initial_conditions(b, D)
    h, _ = conserved(x, v, m)
    lam = 0.0
    n = 0
    trace = []
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        k1x, k1v = v, accel(x, h, m)
        k2x, k2v = v + 0.5 * dt * k1v, accel(x + 0.5 * dt * k1x, h, m)
        k3x, k3v = v + 0.5 * dt * k2v, accel(x + 0.5 * dt * k2x, h, m)
        k4x, k4v = v + dt * k3v, accel(x + dt * k3x, h, m)
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        lam += dt
        n += 1
        if record_every and n % record_every == 0:
            trace.append((lam, *conserved(x, v, m)))
    return _pack(x, v, b, n, lam, trace, m, D)


def integrate_verlet(b, dt, D=800.0, lam_max=2.0e5, record_every=0):
    """Velocity Verlet / leapfrog: symplectic, second order, h held fixed."""
    x, v = initial_conditions(b, D)
    h, _ = conserved(x, v)
    lam = 0.0
    n = 0
    trace = []
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        v = v + 0.5 * dt * accel(x, h)
        x = x + dt * v
        v = v + 0.5 * dt * accel(x, h)
        lam += dt
        n += 1
        if record_every and n % record_every == 0:
            trace.append((lam, *conserved(x, v)))
    return _pack(x, v, b, n, lam, trace, m=M, D=D)


_CBRT2 = 2.0 ** (1.0 / 3.0)
W1 = 1.0 / (2.0 - _CBRT2)
W0 = -_CBRT2 / (2.0 - _CBRT2)


def _yoshida_step(x, v, h, dt, m: float = M):
    """4th-order symplectic composition of three Verlet steps (Yoshida triple jump)."""
    x, v = _step("verlet", x, v, h, W1 * dt, m)
    x, v = _step("verlet", x, v, h, W0 * dt, m)
    x, v = _step("verlet", x, v, h, W1 * dt, m)
    return x, v


def integrate_yoshida(b, dt, D=800.0, lam_max=2.0e5, record_every=0):
    """4th-order symplectic: the fair opponent for RK4."""
    x, v = initial_conditions(b, D)
    h, _ = conserved(x, v)
    lam, n, trace = 0.0, 0, []
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        x, v = _yoshida_step(x, v, h, dt)
        lam += dt
        n += 1
        if record_every and n % record_every == 0:
            trace.append((lam, *conserved(x, v)))
    return _pack(x, v, b, n, lam, trace, m=M, D=D)


def integrate_from(x0, v0, dt=0.5, D=800.0, lam_max=2.0e5, m: float = M, method="rk4"):
    """Integrate a ray from an arbitrary state. Used by the pinhole camera."""
    x, v = np.array(x0, float), np.array(v0, float)
    h, _ = conserved(x, v, m)
    lam, n = 0.0, 0
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        x, v = _step(method, x, v, h, dt, m)
        lam += dt
        n += 1
    return _pack(x, v, h, n, lam, [], m, D)


def integrate_reference(b, D=800.0, rtol=1e-12):
    """DOP853 at machine-level tolerance: the 'ground truth' curve."""
    from scipy.integrate import solve_ivp

    x0, v0 = initial_conditions(b, D)
    h0, _ = conserved(x0, v0)
    y0 = np.concatenate([x0, v0])

    def rhs(_lam, y):
        x, v = y[:3], y[3:]
        return np.concatenate([v, accel(x, h0)])

    hit_horizon = lambda _l, y: _norm(y[:3]) - R_HORIZON

    hit_horizon.terminal = True
    hit_horizon.direction = -1
    sol = solve_ivp(rhs, (0.0, 2.0e5), y0, method="DOP853",
                    rtol=rtol, atol=1e-14, events=hit_horizon, dense_output=False)
    y = sol.y[:, -1]
    return _pack(y[:3], y[3:], b, sol.y.shape[1], sol.t[-1], [], D=D)


def _pack(x, v, b, n, lam, trace, m: float = M, D: float = 800.0):
    h, e = conserved(x, v, m)
    r = _norm(x)
    if r < R_HORIZON:
        status = "captured"
    elif r > 0.9 * D and np.dot(x, v) > 0.0:
        status = "escaped"
    else:
        status = "unfinished"
    return dict(x=x, v=v, b=b, steps=n, lam=lam, h=h, E=e, r=r, status=status,
                trace=np.array(trace) if trace else np.zeros((0, 3)))


# --------------------------------------------------------------------- optics
def deflection(res):
    """Total bending angle between the asymptotic incoming and outgoing directions."""
    _, v0 = initial_conditions(res["b"])
    v1 = res["v"] / _norm(res["v"])
    v0 = v0 / _norm(v0)
    return float(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0)))


def _swept(P, axis):
    """Signed angle swept by consecutive position vectors, summed."""
    a, b = P[:-1], P[1:]
    na, nb = _norm(a), _norm(b)
    sin = np.sum(a * np.cross(b, axis), axis=1) / (na * nb)
    cos = np.sum(a * b, axis=1) / (na * nb)
    return float(np.sum(np.arctan2(sin, cos)))


def _angle(u, v, axis):
    """Signed angle from u to v about `axis`, in (-pi, pi]."""
    sin = np.dot(np.cross(u, v), axis)
    cos = np.dot(u, v)
    return float(np.arctan2(sin, cos))


def winding(ray):
    """Total angle swept about the hole, in radians, legs from infinity included.

    `ray` is either the dict returned by :func:`path` (positions plus the two end
    velocities) or a bare (n,3) array of positions.

    A ray that is not bent sweeps exactly `pi`, so

        swept = pi + deflection,     sheets = (swept - pi) / 2 pi

    and `sheets` is the winding number: 0 for the primary image, 1 for the first
    photon ring, and so on. That integer is the label that decides whether two
    rays landing on the same sky point are *the same image* or *two images* - the
    question :mod:`limence.injectivity` asks but cannot answer on its own.

    The total turn is `pi + deflection` only while the deflection is below `pi`;
    `deflection()` is an arccos, so once a ray turns past half a circle it reports
    `2 pi - alpha` instead of `alpha`. The swept angle here does not wrap, which is
    the point: a ray that winds has to be distinguishable from one that does not.

    The two straight legs are not optional. A path that starts at r = 800 and
    ends at r = 800 sweeps `pi - 2 atan(b/D)` in a vacuum, which for `b = 6` and
    `D = 800` is 0.015 rad short of `pi` - the same size as the deflection itself
    at `b = 20`. Measured on the raw path, every sheet index would be off by a
    fraction of a turn, and the error would be largest exactly where the sheets
    matter.
    """
    if isinstance(ray, dict):
        P = np.asarray(ray["P"], dtype=np.float64)
        v0, v1 = ray["v0"], ray["v1"]
    else:
        P, v0, v1 = np.asarray(ray, dtype=np.float64), None, None
    if P.ndim != 2 or P.shape[0] < 2:
        raise ValueError("winding() needs at least two positions")
    axis = np.cross(P[0], P[1])
    n = _norm(axis)
    if n == 0.0:
        return float("nan")          # radial ray: no orbital plane
    axis = axis / n
    total = _swept(P, axis)
    if v0 is not None:
        total += _angle(-v0, P[0], axis) + _angle(P[-1], v1, axis)
    return total


def path(b, dt=0.25, D=800.0, lam_max=2.0e5, m: float = M, stride=1):
    """One ray's positions, with the two end velocities: the input `winding` needs.

    `stride` keeps every k-th point. It costs accuracy in the swept angle only
    where the ray turns quickly, i.e. near the photon sphere, so the default
    keeps every step.
    """
    x, v = initial_conditions(b, D)
    h, _ = conserved(x, v, m)
    v_start = v.copy()
    out = [x.copy()]
    lam, n = 0.0, 0
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        x, v = _step("rk4", x, v, h, dt, m)
        lam += dt
        n += 1
        if n % stride == 0:
            out.append(x.copy())
    out.append(x.copy())
    return dict(P=np.array(out), v0=v_start, v1=v.copy(), steps=n, lam=lam,
                captured=bool(_norm(x) < R_HORIZON), b=b)


def critical_impact_parameter(integrator, dt, lo=4.0, hi=8.0, tol=1e-4, **kw):
    """Bisection on capture: returns the largest b that is captured... (b_c)."""
    f = lambda b: 1 if integrator(b, dt, **kw)["status"] == "captured" else 0
    assert f(lo) == 1 and f(hi) == 0, "bracket does not straddle the shadow edge"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _step(method, x, v, h, dt, m: float = M):
    if method == "verlet":
        v = v + 0.5 * dt * accel(x, h)
        x = x + dt * v
        v = v + 0.5 * dt * accel(x, h)
    elif method == "rk4":
        k1x, k1v = v, accel(x, h, m)
        k2x, k2v = v + 0.5 * dt * k1v, accel(x + 0.5 * dt * k1x, h, m)
        k3x, k3v = v + 0.5 * dt * k2v, accel(x + 0.5 * dt * k2x, h, m)
        k4x, k4v = v + dt * k3v, accel(x + dt * k3x, h, m)
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    else:
        raise ValueError(method)
    return x, v


def propagate(method, x0, v0, dt, lam_end, m: float = M):
    """Fixed affine length: exactly lam_end (integer number of steps)."""
    x, v = np.array(x0, float), np.array(v0, float)
    h, _ = conserved(x, v, m)
    n = int(round(lam_end / dt))
    for _ in range(n):
        x, v = _step(method, x, v, h, dt, m)
    return x, v


def phase_space_volume(method, b, dt, lam_end=400.0, eps=1e-5, D=800.0):
    """det of the 4x4 Jacobian d(x_f,y_f,vx_f,vy_f)/d(x_0,y_0,vx_0,vy_0).

    This is the Liouville volume element.  A symplectic integrator preserves it
    exactly (=1 to roundoff) at any step size; RK4 preserves it only to O(dt^5)
    per step, so the defect accumulates as the number of steps grows.  The
    difference is only visible once the finite-difference noise is pushed below
    it, hence central differences with one Richardson step.
    """
    x0, v0 = initial_conditions(b, D)
    y0 = np.concatenate([x0, v0])
    idx = [0, 1, 3, 4]  # x, y, vx, vy  (the planar section the motion lives in)

    def f(y):
        xf, vf = propagate(method, y[:3], y[3:], dt, lam_end)
        return np.concatenate([xf, vf])[idx]

    def jac(h):
        J = np.zeros((4, 4))
        for k, j in enumerate(idx):
            dp = np.zeros(6)
            dp[j] += h
            J[:, k] = (f(y0 + dp) - f(y0 - dp)) / (2.0 * h)
        return J

    J1 = jac(eps)
    J2 = jac(2.0 * eps)
    J = (4.0 * J2 - J1) / 3.0  # Richardson: O(h^4)
    return float(np.linalg.det(J))


# --------------------------------------------------------------- batched kernel
def _accel_rows(x, h, m=M):
    """Row-wise accel, with the same operation order as accel()."""
    r = _norm(x)
    c = ((-3.0 * m) * h) * h
    return (c[:, None] * x) / _pow(r, 5)[:, None]


def integrate_many(b, dt, D=800.0, lam_max=2.0e5, m=M, out=None, backend="numpy"):
    """Trace a bundle of rays that all start at x = (-D, b, 0) moving in +x.

    `backend` selects the kernel: `"numpy"` (default, the reference) or
    `"numba"` if it is installed. See :mod:`limence.backends`.

    `b` may be a scalar or an array; one RK4 trajectory is advanced per entry.
    The arithmetic is the same expression tree as :func:`integrate_rk4`, so the
    results are bitwise identical to running the scalar integrator in a loop
    (checked by tests/test_batch.py, sha256 over the float64 payload).

    Parameters
    ----------
    b : float or array_like
        Impact parameters.
    dt : float
        Fixed affine step, > 0.
    D : float
        Camera distance and "at infinity" radius.
    lam_max : float
        Affine parameter budget; rays that exceed it are `TRUNCATED`.
    m : float
        Mass, default 1 (units G = c = M = 1).
    out : dict, optional
        Preallocated output (see :class:`limence._types.RayBatch`) to reuse across
        calls without allocating.

    Returns
    -------
    dict
        Struct-of-arrays with keys x (n,3), v (n,3), h (n,), E (n,),
        steps (n,), lam (n,), status (n,) int8 - see `limence.STATUS_NAMES`.
    """
    if backend != "numpy":
        from .backends import get

        return get(backend)(b, dt, D=D, lam_max=lam_max, m=m, out=out)
    return _integrate_many_numpy(b, dt, D=D, lam_max=lam_max, m=m, out=out)


def _integrate_many_numpy(b, dt, D=800.0, lam_max=2.0e5, m=M, out=None):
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
    x, v, h, E = out["x"], out["v"], out["h"], out["E"]
    steps, lam, status = out["steps"], out["lam"], out["status"]
    if x.shape != (n, 3) or v.shape != (n, 3) or h.shape != (n,):
        raise ValueError(f"out arrays do not match a batch of {n} rays")

    steps[:] = 0
    lam[:] = 0.0
    status[:] = TRUNCATED

    x[:, 0] = -D
    x[:, 1] = b_arr
    x[:, 2] = 0.0
    v[:, 0] = 1.0
    v[:, 1] = 0.0
    v[:, 2] = 0.0

    h[:] = _norm(np.cross(x, v))
    r0 = _norm(x)
    E[:] = np.sum(v * v, axis=1) - 2.0 * m * h * h / _pow(r0, 3)

    active = np.ones(n, dtype=bool)
    elapsed = 0.0
    while elapsed < lam_max:
        ia = np.flatnonzero(active)
        if ia.size == 0:
            break
        xa, va, ha = x[ia], v[ia], h[ia]
        k1v = _accel_rows(xa, ha, m)
        x2 = xa + 0.5 * dt * va
        v2 = va + 0.5 * dt * k1v
        k2v = _accel_rows(x2, ha, m)
        x3 = xa + 0.5 * dt * v2
        v3 = va + 0.5 * dt * k2v
        k3v = _accel_rows(x3, ha, m)
        x4 = xa + dt * v3
        v4 = va + dt * k3v
        k4v = _accel_rows(x4, ha, m)
        x[ia] = xa + dt / 6.0 * (va + 2 * v2 + 2 * v3 + v4)
        v[ia] = va + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        elapsed += dt
        steps[ia] += 1
        lam[ia] += dt
        r = _norm(x[ia])
        done = (r < R_HORIZON) | ((r > D) & (np.sum(x[ia] * v[ia], axis=1) > 0.0))
        active[ia[done]] = False

    r = _norm(x)
    turned = np.sum(x * v, axis=1) > 0.0
    status[:] = TRUNCATED
    status[r < R_HORIZON] = CAPTURED
    status[(r > 0.9 * D) & turned & (r >= R_HORIZON)] = ESCAPED
    return out
