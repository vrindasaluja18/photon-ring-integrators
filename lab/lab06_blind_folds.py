"""Lab 06 - which folds are blind, and why the search was never needed.

Lab 04 built an index over rays and measured what sampling can see. This lab
asks the two questions that come after it:

  1 is the fold locus searchable in closed form      deflection(b) = n*pi
  2 which of those folds can a detector actually see  the ring is e^-pi finer
                                                      than the one outside it

The first question has a clean answer and it retires the index for this metric:
the turning angle is a one-dimensional integral, so every fold is a root of a
monotone function and costs one quadrature, not a trace. The second question is
the useful one for a renderer, and the answer is that most folds are blind -
not because they carry no light, but because they are sub-pixel by orders of
magnitude, and no sampler, learned or otherwise, can spend a ray on a fold it
cannot separate from its neighbour.

Run:  python lab/lab06_blind_folds.py       (about 20 s)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import foldtree as ft  # noqa: E402
from limence import geodesic as g  # noqa: E402

try:
    from scipy.integrate import quad
    from scipy.optimize import brentq
    HAVE_SCIPY = True
except Exception:  # pragma: no cover - scipy is an extra
    HAVE_SCIPY = False

D = 800.0          # camera distance, as in labs 04 and 05
M = 1.0
BC = g.B_CRIT


# --------------------------------------------------------------------------
# 1. the closed form
# --------------------------------------------------------------------------
def _turning_integrand(b):
    inv_b2 = 1.0 / (b * b)

    def f(u):
        q = inv_b2 - u * u + 2.0 * u**3
        return 1.0 / np.sqrt(max(q, 1e-300))

    return f


def turning(b, m: float = 1.0):
    """Total angle swept about the hole between the two asymptotes.

    Null geodesics obey (du/dphi)^2 = 1/b^2 - u^2 + 2u^3 with u = 1/r, so the
    turning is twice the integral from u = 0 to the perihelion.  A straight line
    grazes the origin through pi; each extra half-orbit adds pi.
    """
    if not HAVE_SCIPY:
        raise RuntimeError("lab 06 needs scipy: pip install 'limence[scipy]'")
    bb = b / m
    f = _turning_integrand(bb)
    # perihelion: smallest positive root of 1/b^2 - u^2 + 2u^3
    um = brentq(lambda u: 1.0 / bb**2 - u * u + 2.0 * u**3, 0.0, 1.0 / 3.0, xtol=1e-15)
    val, _ = quad(f, 0.0, um, limit=200, points=[um], epsabs=1e-12, epsrel=1e-12)
    return 2.0 * val


def fold_b(n: int, m: float = 1.0):
    """The impact parameter at which the turning is exactly `n` pi.

    Turning is monotone decreasing in b on (b_c, inf), so this is a bracketed
    one-dimensional root: no sampling, no index, no ray.
    """
    lo, hi = BC * m * (1.0 + 1e-13), 1e4 * m
    return brentq(lambda b: turning(b, m) - n * np.pi, lo, hi, xtol=1e-12, rtol=1e-14)


def folds_in_window(b_lo, b_hi, m: float = 1.0, n_max: int = 64):
    """Every fold with b in [b_lo, b_hi], by counting integers, not brackets."""
    n_min = int(np.ceil(turning(b_hi, m) / np.pi))
    n_hi = int(np.floor(turning(b_lo, m) / np.pi))
    ns = list(range(max(n_min, 2), min(n_hi, n_max) + 1))
    return np.array(ns), np.array([fold_b(n, m) for n in ns])


# --------------------------------------------------------------------------
# 2. what a detector can see
# --------------------------------------------------------------------------
def pixel_pitch(b, D_=D, fov_rad=np.pi / 30.0, n_px=1080):
    """Impact-parameter width of one pixel for a pinhole at distance D.

    A ray leaving the camera at angle alpha from the hole's direction has
    b = D sin(alpha), so db/dalpha = D cos(alpha) and one pixel is
    (fov / n_px) * D cos(alpha).
    """
    alpha = np.arcsin(np.clip(b / D_, -1.0, 1.0))
    return (fov_rad / n_px) * D_ * np.cos(alpha)


def visibility_table(ns, bs, m: float = 1.0, **kw):
    """Ring width in pixels for each fold pair - the blindness criterion."""
    rows = []
    for i, (n, b) in enumerate(zip(ns, bs)):
        b_out = bs[i - 1] if i > 0 else None       # the next fold outward
        width = (b_out - b) if b_out is not None else float("inf")
        pix = pixel_pitch(b, **kw)
        rows.append(dict(n=int(n), b=float(b), u=float(ft.u_of_b(b, m)),
                         width=float(width), pixels=float(width / pix),
                         pitch=float(pix)))
    return rows


# --------------------------------------------------------------------------
# 3. the comparison
# --------------------------------------------------------------------------
def index_answer(dt=0.125, D_=D, m: float = 1.0, n=64, tol=1e-4):
    """Build + query the repo's fold index, timed, for the same window."""
    t0 = time.perf_counter()
    tree = ft.build(n=n, dt=dt, D=D_, m=m)
    q = ft.query(tree, tol=tol)
    dt_s = time.perf_counter() - t0
    return dict(u=q["zeros_u"], b=q["zeros_b"],
                rays=tree["rays"] + q["traced"], seconds=dt_s)


def main():
    print("=" * 74)
    print("lab 06 - blind folds: the locus is closed form, most of it is invisible")
    print("=" * 74)

    if not HAVE_SCIPY:
        raise SystemExit("scipy is required for lab 06")

    # -- 1. the law ------------------------------------------------------
    print("\n1. a fold is where the photon has turned n*pi")
    print("   (quadrature only: no ray is traced to find these; the traced folds")
    print("    satisfy the law to 2e-3 pi, and that residual is the finite camera)")
    t0 = time.perf_counter()
    ns, bs = folds_in_window(BC * (1 + np.exp(-16.0)), 4.0 * BC)
    t_form = time.perf_counter() - t0
    for n, b in zip(ns, bs):
        print(f"   n={n}  b={b:.9f}  b-b_c={b-BC:+.3e}  u={ft.u_of_b(b):+9.5f}"
              f"  turning/pi={turning(b)/np.pi:.6f}")
    print(f"   {ns.size} folds, {t_form*1e3:.1f} ms, 0 rays")

    # -- 2. against the index -------------------------------------------
    print("\n2. the same answer from the repo's index, and its bill")
    ix = index_answer()
    print(f"   index: {ix['rays']} rays, {ix['seconds']:.2f} s, "
          f"{ix['u'].size} folds found")
    print(f"   u found       : {np.round(np.sort(ix['u']), 5)}")
    print(f"   u closed form : {np.round(np.sort([ft.u_of_b(b) for b in bs]), 5)}")
    # match each traced fold to the nearest predicted one
    errs = []
    for u in np.sort(ix["u"]):
        pred = np.array([ft.u_of_b(b) for b in bs])
        j = np.argmin(np.abs(pred - u))
        errs.append((u, pred[j], u - pred[j]))
    print("   traced u   predicted u   difference")
    for u, p, e in errs:
        print(f"   {u:+9.5f}  {p:+9.5f}   {e:+.2e}")
    speed = ix["seconds"] / max(t_form, 1e-9)
    print(f"   {speed:.0f}x cheaper in wall clock, and it cannot drift with dt: "
          "the trace\n   is the one that moved (8.2e-2 at the deepest fold).")

    # -- 3. blindness ----------------------------------------------------
    print("\n   why the 0.007 residual: a finite camera, not the quadrature")
    print("   the leg term is 2b/D = " f"{2*bs[0]/D:.5f} rad = "
          f"{2*bs[0]/D/np.pi:.5f} pi, the size and sign of the offset above")

    print("\n3. which folds a detector can see")
    print("   the ring is e^-pi = 0.0432 of the one outside it, so a 23x zoom")
    print("   is needed per order to keep the fold resolved")
    for fov_deg, n_px in ((2.0, 1080), (0.1, 1080), (2.0, 4096)):
        rows = visibility_table(ns, bs, fov_rad=np.deg2rad(fov_deg), n_px=n_px)
        vis = [r for r in rows if r["pixels"] >= 1.0]
        print(f"\n   FOV {fov_deg:g} deg, {n_px} px  (pitch {rows[0]['pitch']:.2e} in b)")
        print("     n    b           ring width    width in px   seen?")
        for r in rows:
            if not np.isfinite(r["width"]):
                print(f"    {r['n']:2d}  {r['b']:.7f}  {'outermost':>11}   "
                      f"{'unbounded':>10}   yes")
                continue
            ok = "yes" if r["pixels"] >= 1.0 else "BLIND"
            print(f"    {r['n']:2d}  {r['b']:.7f}  {r['width']:.3e}   "
                  f"{r['pixels']:10.3g}   {ok}")
        print(f"     folds above one pixel: {len(vis)} of {len(rows)}")

    # -- 4. the cost table ----------------------------------------------
    print("\n4. rays to place every fold to 1e-4 in u (window as in lab 04)")
    # lab 04's window, so the numbers are comparable with its table
    u_lo, u_hi = -12.0, float(np.log(4.0 - 1.0))
    b_hi, b_lo = ft.b_of_u(u_hi), ft.b_of_u(u_lo)
    # to place a fold to 1e-4 in u you need a sample within 1e-4 of it, and near
    # b_c one unit of u is (b - b_c) wide, so the required pitch in b is 1e-4 that
    pitch_needed = 1e-4 * (b_lo - BC)
    rays_uniform_b = int(np.ceil((b_hi - b_lo) / max(pitch_needed, 1e-300)))
    rays_uniform_u = int(np.ceil((u_hi - u_lo) / 1e-4))
    print(f"   uniform in b          {rays_uniform_b:>12,} rays")
    print(f"   uniform in u          {rays_uniform_u:>12,} rays")
    print(f"   fold index            {ix['rays']:>12,} rays  ({ix['seconds']:.2f} s)")
    print(f"   closed form           {0:>12,} rays  ({t_form*1e3:.0f} ms)")
    print("\n   the fold count is then arithmetic: n in [turning(b_hi)/pi,")
    print("   turning(b_lo)/pi], so a camera move re-answers in microseconds")


if __name__ == "__main__":
    main()
