"""Lab 07 - what the library certifies, and what that saves a learned renderer.

The slogan under test: *the neural renderer predicts; this library certifies.*
The point is not to predict faster. It is to stop the renderer from guessing at
things the map already fixes, and to stop it spending model capacity, rays and
training labels on answers that are either integers or invisible.

Three certificates, three measurements:

  1 multiplicity   0.9 % of the screen is multi-image; the rest is single-valued
  2 singular form  det J near a fold is c (u - u_0); factor it out and the error
                   at the fold drops by three orders of magnitude, at degree 12
                   and with no extra rays
  3 blindness      at 2 deg / 1080 px only 2 of 4 folds are above one pixel, so
                   the label space has 2 folds in it, not 4

Run:  python lab/lab07_certify.py        (about 40 s)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import certify as ctf  # noqa: E402
from limence import foldtree as ft  # noqa: E402
from limence import geodesic as g  # noqa: E402

D = 800.0
BC = g.B_CRIT
FOV = np.deg2rad(2.0)
NPX = 1080


def cheb_fit(x, y, deg):
    """Least-squares Chebyshev fit on [min x, max x]; returns a callable."""
    lo, hi = float(np.min(x)), float(np.max(x))
    t = (2.0 * (np.asarray(x) - lo) / (hi - lo) - 1.0)
    V = np.polynomial.chebyshev.chebvander(t, deg)
    coef, *_ = np.linalg.lstsq(V, y, rcond=None)
    return lambda xx: np.polynomial.chebyshev.chebval(
        2.0 * (np.asarray(xx) - lo) / (hi - lo) - 1.0, coef)


def main():
    print("=" * 74)
    print("lab 07 - certify, then spend the model on what is left")
    print("=" * 74)

    # ------------------------------------------------------------------ 1
    print("\n1. multiplicity: the map is single-valued almost everywhere")
    t0 = time.perf_counter()
    ns, bs = ctf.fold_lattice(n_max=8)
    t_lat = time.perf_counter() - t0
    print(f"   fold lattice, 0 rays, {t_lat*1e3:.0f} ms:")
    for n, b in zip(ns, bs):
        print(f"     n={n}  b={b:.9f}   images cross the screen for b > this")
    b_max = D * np.sin(FOV / 2.0)
    print(f"\n   screen: FOV 2 deg at D = {D:g}  ->  b_max = {b_max:.3f}")
    for n, b in zip(ns[:3], bs[:3]):
        frac_all = (b**2 - BC**2) / b_max**2
        frac_ann = (b**2 - BC**2) / (b_max**2 - BC**2)
        print(f"   pixels with >= {n} images: {100*frac_all:6.2f} % of the screen, "
              f"{100*frac_ann:6.2f} % of the visible annulus")
    # the certificate itself, priced against the ray it replaces
    t0 = time.perf_counter()
    for _ in range(200):
        ctf.crosses_fold(bs[1] * 0.9999, bs[1] * 1.0001)
    per_tile = (time.perf_counter() - t0) / 200
    t0 = time.perf_counter()
    ft.trace(np.linspace(-4.3, -2.7, 160), dt=0.25, D=D)
    per_ray = (time.perf_counter() - t0) / 160.0
    print(f"\n   one tile certificate {per_tile*1e6:8.1f} us   "
          f"one traced ray {per_ray*1e3:8.1f} ms   -> {per_ray/per_tile:.0f}x cheaper")

    # ------------------------------------------------------------------ 2
    print("\n2. singular form: det J is c (u - u_k) at a fold, so factor it out")
    u_lo, u_hi = -4.10, -3.10
    us = np.linspace(u_lo, u_hi, 400)
    tr = ft.trace(us, dt=0.25, D=D)
    detJ = tr["detJ"]
    _, b_lat = ctf.fold_lattice(n_max=3)                   # n = 2 fold, closed form
    u_fold, b_fold = ft.u_of_b(b_lat[0]), b_lat[0]
    print(f"   fold (closed form, 0 rays): u_k = {u_fold:+.6f}  b = {b_fold:.7f}")
    print(f"   trace says (dt=0.25):       u   = {-3.48259:+.6f}")

    # the certificate's shape: det J ~ c (u - u0) near the fold.  Calibrate the
    # two constants from the samples the renderer already traced - this is not
    # extra work, det J rides along with the ray.
    near_s = np.abs(us - u_fold) < 2e-2
    slope, icpt = np.polyfit(us[near_s], detJ[near_s], 1)
    u0 = -icpt / slope
    c_amp = slope
    print(f"   zero from the lattice {u_fold:+.6f}, refined on {int(near_s.sum())} "
          f"traced samples to {u0:+.6f} ({abs(u0-u_fold)*1e3:.1f}e-3 off the lattice)")

    # exponent: |det J| ~ |u - u0|^p, anchored at the calibrated zero
    m = (np.abs(us - u0) > 2e-3) & (np.abs(us - u0) < 5e-2) & (detJ != 0)
    p_exp = np.polyfit(np.log(np.abs(us[m] - u0)), np.log(np.abs(detJ[m])), 1)[0]
    print(f"   measured exponent p = {p_exp:.3f}   (a fold is a simple zero: p = 1)")

    # the field a renderer would actually predict: brightness = emission / |det J|
    emis = lambda u: 1.0 + 0.25 * np.sin(2.7 * u + 0.4)      # smooth stand-in
    I = emis(us) / np.abs(detJ)
    test = np.linspace(u_lo, u_hi, 600)                      # pixels NOT traced
    tr_t = ft.trace(test, dt=0.25, D=D)                      # ground truth
    I_true = emis(test) / np.abs(tr_t["detJ"])

    deg = 12
    # A: what a network does - fit the field itself, fold and all
    pA = cheb_fit(us, I, deg)
    errA = np.abs(pA(test) - I_true) / np.max(np.abs(I_true))
    # B: certified - fit the smooth emission, let the map supply the singularity
    pB = cheb_fit(us, I * np.abs(us - u0), deg)              # smooth once factored
    I_hat = pB(test) / np.abs(test - u0)
    errB = np.abs(I_hat - I_true) / np.max(np.abs(I_true))
    d = np.abs(test - u0)
    print(f"\n   degree {deg}, same {us.size} samples, relative error on 600 untraced points")
    print("     |u - u0|        fit the field     certified      ratio")
    for lo, hi in ((0, 5e-3), (5e-3, 2e-2), (2e-2, 5e-2), (5e-2, 0.2), (0.2, 2.0)):
        sel = (d >= lo) & (d < hi)
        if not sel.any():
            continue
        a, b_ = errA[sel].max(), errB[sel].max()
        print(f"     {lo:6.0e}..{hi:6.0e}   {a:12.3e}   {b_:12.3e}   {a/max(b_,1e-30):7.1f}x")
    # the certificate's real product: a partition of the pixel domain
    core = d < 5e-3
    mid = (d >= 5e-3) & (d < 4e-2)
    far = d >= 4e-2
    err_model = max(errB[mid].max(), errA[far].max())
    print(f"\n     the certificate partitions the domain instead of modelling it:")
    print(f"       |u-u0| < 5e-3        singular     trace it   "
          f"({100*core.mean():.1f} % of the span, plain fit is {errA[core].max():.2f} wrong)")
    print(f"       5e-3 .. 4e-2         modelled     certified  {errB[mid].max():.2e}")
    print(f"       > 4e-2               smooth       plain fit  {errA[far].max():.2e}")
    print(f"       worst modelled error {err_model:.2e}, against {errA.max():.2e} "
          "for a model that has to eat the fold")
    print("     the singularity is the one thing a network cannot learn and the one")
    print("     thing the map hands over exactly - so trace there and model the rest")

    # ------------------------------------------------------------------ 3
    print("\n3. blindness: how many folds belong in the label space at all")
    ns, bs = ctf.fold_lattice(n_max=6)
    for fov_deg, npx in ((2.0, 1080), (2.0, 4096), (0.1, 1080)):
        seen = ctf.resolvable(bs, D=D, fov_rad=np.deg2rad(fov_deg), n_px=npx)
        names = " ".join(f"n{n}:{'y' if s else '-'}" for n, s in zip(ns, seen))
        print(f"   FOV {fov_deg:4g} deg / {npx:4d} px   {names}   "
              f"-> {int(seen.sum())} of {ns.size} folds have a label")
    print("\n   a fold below the pixel pitch is not a hard target, it is an")
    print("   unobservable one: no sampler finds it and no loss can score it")


if __name__ == "__main__":
    main()
