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

M = 1.0
R_HORIZON = 2.0 * M
R_PHOTON = 3.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M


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
    h = np.linalg.norm(np.cross(x, v))
    r = np.linalg.norm(x)
    e2 = float(np.dot(v, v)) - 2.0 * m * h * h / r**3
    return h, np.sqrt(max(e2, 0.0))


def accel(x, h, m: float = M):
    """x'' = -3 m h^2 x / r^5   (exact for null geodesics)."""
    r = np.linalg.norm(x)
    return -3.0 * m * h * h * x / r**5


def potential(x, h, m: float = M):
    """V with -dV/dx = accel:  V = -(3/4) m h^2 / r^4."""
    return -0.75 * m * h * h / np.linalg.norm(x) ** 4


# ------------------------------------------------------------------ integrators
def _stop(x, v, D, r_stop):
    r = np.linalg.norm(x)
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
    return _pack(x, v, b, n, lam, trace, m)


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
    return _pack(x, v, b, n, lam, trace)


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
    return _pack(x, v, b, n, lam, trace)


def integrate_from(x0, v0, dt=0.5, D=800.0, lam_max=2.0e5, m: float = M, method="rk4"):
    """Integrate a ray from an arbitrary state. Used by the pinhole camera."""
    x, v = np.array(x0, float), np.array(v0, float)
    h, _ = conserved(x, v, m)
    lam, n = 0.0, 0
    while not _stop(x, v, D, R_HORIZON) and lam < lam_max:
        x, v = _step(method, x, v, h, dt, m)
        lam += dt
        n += 1
    return _pack(x, v, h, n, lam, [], m)


def integrate_reference(b, D=800.0, rtol=1e-12):
    """DOP853 at machine-level tolerance: the 'ground truth' curve."""
    from scipy.integrate import solve_ivp

    x0, v0 = initial_conditions(b, D)
    h0, _ = conserved(x0, v0)
    y0 = np.concatenate([x0, v0])

    def rhs(_lam, y):
        x, v = y[:3], y[3:]
        return np.concatenate([v, accel(x, h0)])

    hit_horizon = lambda _l, y: np.linalg.norm(y[:3]) - R_HORIZON

    hit_horizon.terminal = True
    hit_horizon.direction = -1
    sol = solve_ivp(rhs, (0.0, 2.0e5), y0, method="DOP853",
                    rtol=rtol, atol=1e-14, events=hit_horizon, dense_output=False)
    y = sol.y[:, -1]
    return _pack(y[:3], y[3:], b, sol.y.shape[1], sol.t[-1], [])


def _pack(x, v, b, n, lam, trace, m: float = M):
    h, e = conserved(x, v, m)
    r = np.linalg.norm(x)
    if r < R_HORIZON:
        status = "captured"
    elif r > 0.9 * 800.0:
        status = "escaped"
    else:
        status = "unfinished"
    return dict(x=x, v=v, b=b, steps=n, lam=lam, h=h, E=e, r=r, status=status,
                trace=np.array(trace) if trace else np.zeros((0, 3)))


# --------------------------------------------------------------------- optics
def deflection(res):
    """Total bending angle between the asymptotic incoming and outgoing directions."""
    _, v0 = initial_conditions(res["b"])
    v1 = res["v"] / np.linalg.norm(res["v"])
    v0 = v0 / np.linalg.norm(v0)
    return float(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0)))


def winding(res):
    """Total angle swept in the orbital plane, in radians (2*pi per full lap)."""
    x, v = res["x"], res["v"]
    tr = res["trace"]
    if len(tr) == 0:
        return float("nan")
    return float("nan")  # populated by metrics.winding_from_path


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
