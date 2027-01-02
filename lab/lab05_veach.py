"""Lab 05 - the thesis maths behind the sampler.

Labs 01-04 engineered the kernel and the search. This one goes back to the
measure theory that the search is an instance of, and answers three questions
that Veach's dissertation settles and this repository had only measured:

 1. The folds are ``3.19 +/- 0.03`` apart in ``u = log(b/b_c - 1)``, and lab 04
    recorded the 1.5 % excess over ``pi`` as "not numerical error". The
    strong-deflection expansion says the spacing is ``pi / |d(alpha)/du|`` with
    ``|d(alpha)/du| -> 1``, so it is ``pi``. Measured here against a DOP853
    reference: the excess over ``pi`` is the fixed-step RK4 phase error.

 2. The same expansion gives every fold in closed form,
    ``u_k = C - k pi`` with ``C = ln[216 (7 - 4 sqrt 3)]``, so near the critical
    curve the fold *search* becomes a prediction plus a certificate: two rays per
    fold, against lab 04's 41-1425.

 3. Fold finding is a root search, so multiple importance sampling does not apply
    to it. Rendering does: a pixel is an integral over the sky, and the natural
    techniques - sample the footprint, sample the sky, sample the source - are
    Veach's glossy-highlight pair. The table is the exact variance of each
    technique, of the balance heuristic, and of the cutoff heuristic, together
    with the theorem 9.2 bound that the balance heuristic is not allowed to beat.

Run:  PYTHONPATH=src python lab/lab05_veach.py      (~3 min, needs scipy)
Writes results/lab05/{lattice,integrator,estimators}.csv and prints the tables.
"""

from __future__ import annotations

import csv
import os

import numpy as np
from scipy.integrate import solve_ivp

from limence import foldtree as ft
from limence import geodesic as g
from limence import tangent as tan

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "lab05")
C_BOZZA = float(np.log(216.0 * (7.0 - 4.0 * np.sqrt(3.0))))  # 2.74136
D = 800.0


def _write(name, rows, header):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([r[h] for h in header])


def _trap(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


# ---------------------------------------------------------------- 1. lattice
def lattice(k_range=range(2, 7), dt=0.25, half=0.15):
    """Predicted fold positions, and two rays each to certify the sign change."""
    rows = []
    for k in k_range:
        u_pred = C_BOZZA - k * np.pi
        d = tan.ray_differential_many(ft.b_of_u([u_pred - half, u_pred + half]),
                                      dt=dt, D=D)["detJ"]
        rows.append(dict(k=k, u_pred=u_pred, b_pred=float(ft.b_of_u(u_pred)),
                         det_lo=float(d[0]), det_hi=float(d[1]),
                         certified=bool(d[0] * d[1] < 0.0), dt=dt))
    return rows


def index_folds(dt=0.25, u_lo=-16.0, u_hi=-1.0, n=1400):
    """The same folds, found by lab 04's index, for comparison."""
    tree = ft.build(u_lo=u_lo, u_hi=u_hi, n=n, dt=dt, D=D)
    q = ft.query(tree, tol=25e-5)
    return dict(u=np.sort(q["zeros_u"]), rays=int(tree["rays"] + q["traced"]))


# ------------------------------------------------- 2/3. the swept-angle test
def swept_hq(b, rtol=1e-12, atol=1e-14):
    """Total angle swept about the hole, with dphi/dlambda = h/r^2 integrated exactly.

    This is the referee for everything a fixed-step RK4 says about winding: a
    near-critical ray lingers at r ~ 3 for an affine time that diverges
    logarithmically, and a fixed step accumulates phase error there.
    """
    x0, v0 = g.initial_conditions(b, D)
    h, _ = g.conserved(x0, v0)

    def rhs(_lam, y):
        x, v = y[:3], y[3:6]
        r = np.sqrt(np.dot(x, x))
        return np.concatenate([v, -3.0 * h * h * x / r**5, [h / (r * r)]])

    def escape(_lam, y):
        return np.sqrt(np.dot(y[:3], y[:3])) - D
    escape.terminal, escape.direction = True, 1

    def horizon(_lam, y):
        return np.sqrt(np.dot(y[:3], y[:3])) - g.R_HORIZON
    horizon.terminal, horizon.direction = True, -1

    sol = solve_ivp(rhs, (0.0, 1e6), np.concatenate([x0, v0, [0.0]]),
                    method="DOP853", rtol=rtol, atol=atol,
                    events=(escape, horizon))
    if sol.t.size == 0 or not np.isfinite(sol.y[0, -1]):
        return float("nan")
    x, v = sol.y[:3, -1], sol.y[3:6, -1]
    axis = np.cross(x0, v0)
    axis /= np.linalg.norm(axis)

    def ang(a, bb):
        return float(np.arctan2(np.dot(np.cross(a, bb), axis), np.dot(a, bb)))

    return float(sol.y[6, -1] + ang(-v0, x0) + ang(x, v))


def swept_rk4(u, dt):
    return float(g.winding(g.path(ft.b_of_u(u), dt=dt)))


def integrator(us=(-13.05, -9.83), dts=(0.25, 0.125, 0.0625, 0.03125),
               local=((-11.0, -9.83), (-9.83, -8.0))):
    """d(swept)/du against the step size: is the 3.19 the physics or the kernel?

    The wide pair spans a factor of 25 in `b - b_c` and is therefore a secant,
    not a derivative; the local pairs are close enough to be one. Both are
    reported, because the number labs 01-04 measured (3.19) is neither.
    """
    rows = []
    for (a, c) in local:
        slope = (swept_hq(ft.b_of_u(c)) - swept_hq(ft.b_of_u(a))) / (c - a)
        rows.append(dict(method=f"DOP853 u {a:g}..{c:g}", dt=0.0, slope=slope,
                         interval=c - a))
    slope = (swept_hq(ft.b_of_u(us[1])) - swept_hq(ft.b_of_u(us[0]))) / (us[1] - us[0])
    rows.append(dict(method="DOP853 wide", dt=0.0, slope=slope, interval=us[1] - us[0]))
    for dt in dts:
        rows.append(dict(method=f"RK4 dt={dt:g}", dt=dt,
                         slope=(swept_rk4(us[1], dt) - swept_rk4(us[0], dt))
                               / (us[1] - us[0]), interval=us[1] - us[0]))
    for r in rows:
        r["spacing"] = float(np.pi / abs(r["slope"]))
        r["excess"] = float(r["spacing"] / np.pi - 1.0)
    return rows


def swept_at_folds(u_folds):
    rows = []
    for u in u_folds:
        s = swept_hq(ft.b_of_u(u))
        rows.append(dict(u=float(u), swept=s, closed_form=C_BOZZA - u,
                         over_pi=s / np.pi, offset=s / np.pi - round(s / np.pi)))
    return rows


# ----------------------------------------------------- 4. the pixel estimator
def _window(u_centre, half, n_quad=8001):
    bc = g.B_CRIT
    u = np.linspace(u_centre - half, u_centre + half, n_quad)
    b = ft.b_of_u(u)
    psi = C_BOZZA - np.log(b / bc - 1.0)
    dpsi_db = 1.0 / (b - bc)
    return b, psi, dpsi_db, C_BOZZA - u_centre


def estimators(u_centre, half, sigma, alpha=0.1):
    """Exact relative standard error of each technique, and of two combinations.

    The integrand is the flux through a screen interval, ``2 pi L(psi) sin(psi)``,
    written per unit ``b`` as ``f = 2 pi L sin(psi) |dpsi/db|``. Every density is
    normalised on the same window, so the numbers are relative errors of the
    *same* integral ``I`` and compare directly (Veach's Fig. 9.10 method, done by
    quadrature instead of sampling, so the table carries no Monte Carlo noise).

    The three techniques are the three a lensed camera actually has: uniform in
    the footprint, uniform in the sky (here uniform in ``u``, because the
    strong-deflection map is affine), and uniform in the source.

    Variance of a combined estimator with one sample per technique:
        ``Var = sum_i int w_i^2 f^2 / p_i  -  sum_i (int w_i f)^2``
    The second term is the squared *per-technique* mean, not ``I^2``: with more
    than one technique the two differ by exactly the gap in theorem 9.2.
    """
    b, psi, dpsi_db, psi0 = _window(u_centre, half)
    L = np.exp(-(((psi - psi0) / sigma) ** 2))
    f = np.abs(2.0 * np.pi * L * np.sin(psi) * np.abs(dpsi_db))
    I = _trap(f, b)
    ps = {
        "footprint": np.full_like(b, 1.0 / (b[-1] - b[0])),
        "sky": np.abs(dpsi_db) / _trap(np.abs(dpsi_db), b),
        "source": L * np.abs(dpsi_db) / _trap(L * np.abs(dpsi_db), b),
    }

    def rel_single(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.sqrt(max(_trap(f * f / d, b) - I * I, 0.0)) / I)

    def rel_combined(ds, cutoff=None):
        if cutoff is None:
            w = [d / sum(ds) for d in ds]
        else:
            top = np.maximum.reduce(ds)
            num = sum(np.where(d >= cutoff * top, d, 0.0) for d in ds)
            w = [np.where(d >= cutoff * top, d, 0.0) / np.where(num > 0, num, 1.0)
                 for d in ds]
        e2 = sum(_trap(wi * wi * f * f / np.maximum(d, 1e-300), b)
                 for wi, d in zip(w, ds))
        mu2 = sum(_trap(wi * f, b) ** 2 for wi in w)
        return float(np.sqrt(max(e2 - mu2, 0.0)) / I)

    singles = [rel_single(d) for d in ps.values()]
    return dict(I=I, footprint=singles[0], sky=singles[1], source=singles[2],
                balance=rel_combined(list(ps.values())),
                cutoff=rel_combined(list(ps.values()), alpha),
                best=min(singles),
                bound=float(np.sqrt(min(singles) ** 2 + (1.0 - 1.0 / len(singles)))))


def estimator_table(u_fold, offsets=(-0.4, 0.0, 0.4, 1.0), half=0.5,
                    sigmas=(0.02, 0.2, 1.0)):
    rows = []
    for d in offsets:
        for s in sigmas:
            rows.append(dict(u_centre=u_fold + d, offset=d, sigma=s,
                             **estimators(u_fold + d, half, s)))
    return rows


def main():
    print("=" * 84)
    print(f"1. the fold lattice: u_k = C - k*pi,  C = ln[216(7-4sqrt3)] = {C_BOZZA:.5f}")
    print("=" * 84)
    lat = lattice()
    print(f"{'k':>3} {'u_pred':>10} {'b_pred':>14} {'detJ(lo)':>11} {'detJ(hi)':>11}  cert")
    for r in lat:
        print(f"{r['k']:3d} {r['u_pred']:10.5f} {r['b_pred']:14.8f} "
              f"{r['det_lo']:11.3e} {r['det_hi']:11.3e}  {r['certified']}")
    lat_deep = lattice(k_range=range(5, 8), dt=0.0625)
    print("at dt=0.0625, where the dt=0.25 index has lost the deepest folds:")
    for r in lat_deep:
        print(f"{r['k']:3d} {r['u_pred']:10.5f} {r['b_pred']:14.8f} "
              f"{r['det_lo']:11.3e} {r['det_hi']:11.3e}  {r['certified']}")
    _write("lattice.csv", lat + lat_deep,
           ["k", "u_pred", "b_pred", "det_lo", "det_hi", "certified", "dt"])

    idx = index_folds()
    print(f"\nfound by the index instead: {np.round(idx['u'], 5)}  for {idx['rays']} rays")
    print("the lattice costs 2 rays per fold and needs no coarse scan")

    print()
    print("=" * 84)
    print("2. a fold is where the total turn is a multiple of pi")
    print("=" * 84)
    sf = swept_at_folds(idx["u"][1:])
    print(f"{'u':>10} {'swept (DOP853)':>15} {'C - u':>10} {'diff':>10} "
          f"{'swept/pi':>10} {'offset/pi':>10}")
    for r in sf:
        print(f"{r['u']:10.5f} {r['swept']:15.6f} {r['closed_form']:10.6f} "
              f"{r['swept'] - r['closed_form']:+10.5f} {r['over_pi']:10.6f} "
              f"{r['offset']:+10.2e}")
    print(f"\noffsets agree across the three folds to {np.ptp([r['offset'] for r in sf]):.1e} "
          "in units of pi")

    print()
    print("=" * 84)
    print("3. the spacing is pi / |d(alpha)/du|, and the 1.5 % is the kernel")
    print("=" * 84)
    it = integrator()
    print(f"{'method':>22} {'d(swept)/du':>13} {'pi/|slope|':>12} {'vs pi':>9}")
    for r in it:
        print(f"{r['method']:>22} {r['slope']:13.5f} {r['spacing']:12.5f} "
              f"{100 * r['excess']:+8.2f}%")
    _write("integrator.csv", it, ["method", "dt", "slope", "spacing", "excess", "interval"])

    print()
    print("=" * 84)
    print("4. the pixel integral: one sample per technique, exact variance")
    print("=" * 84)
    rows = estimator_table(float(idx["u"][2]))
    print(f"{'du':>6} {'sigma':>6} {'I':>10} {'foot':>7} {'sky':>7} {'source':>7} "
          f"{'balance':>8} {'cutoff':>7} {'bound':>7}")
    for r in rows:
        print(f"{r['offset']:+6.1f} {r['sigma']:6.2f} {r['I']:10.3e} "
              f"{r['footprint']:7.3f} {r['sky']:7.3f} {r['source']:7.3f} "
              f"{r['balance']:8.3f} {r['cutoff']:7.3f} {r['bound']:7.3f}")
    _write("estimators.csv", rows,
           ["u_centre", "offset", "sigma", "I", "footprint", "sky", "source",
            "balance", "cutoff", "best", "bound"])
    print(f"\nbest-of-three, worst case: {max(r['best'] for r in rows):.2f}")
    print(f"worst-of-three, worst case: "
          f"{max(max(r['footprint'], r['sky'], r['source']) for r in rows):.2f}")
    print(f"balance heuristic, worst:  {max(r['balance'] for r in rows):.3f}")
    print(f"cutoff heuristic, worst:   {max(r['cutoff'] for r in rows):.3f}")
    print("theorem 9.2 never violated: "
          f"{all(r['balance'] <= r['bound'] + 1e-9 for r in rows)}")
    print(f"sheet demagnification implied by the lattice: e^-pi = {np.exp(-np.pi):.4f}")


if __name__ == "__main__":
    main()
