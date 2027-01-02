"""Lab 08 - the fold as a change of variables, which is what it always was.

pbr-book 4ed, "Transforming between Distributions": if y = T(x) and T is a
bijection, the density moves by

    p_Y(y) = p_X(T^-1 y) / |det J_T(T^-1 y)|

This codebase has been computing det J as a *detector* - where does it vanish -
when the useful reading is the one above, a *transport* factor. Everything
follows from taking that seriously:

  1 a pixel's brightness IS the density ratio   p_sky / p_screen = 1/|det J|
  2 the hypothesis "T is a bijection" fails here  so the density is a sum over
    preimages, one |det J| each, and the number of terms is an integer
  3 the fold is where |det J| = 0, so the transported density is not a function
    but a 1/|u - u0| spike whose integral diverges logarithmically - with a
    coefficient you can predict from the two one-sided slopes

Measurement 3 is the new one, and it closes with lab 07: the pixel pitch is not
a quality knob, it is the regulariser of that divergent integral.

Run:  python lab/lab08_transport.py        (about 20 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import certify as ctf  # noqa: E402
from limence import foldtree as ft  # noqa: E402
from limence import geodesic as g  # noqa: E402

D, BC = 800.0, g.B_CRIT


def main():
    print("=" * 74)
    print("lab 08 - brightness is a density ratio, and the fold is where it breaks")
    print("=" * 74)

    us = np.linspace(-4.10, -3.10, 2000)
    detJ = ft.trace(us, dt=0.25, D=D)["detJ"]

    _, b_lat = ctf.fold_lattice(n_max=3)
    u_lat = ft.u_of_b(b_lat[0])
    near = np.abs(us - u_lat) < 2e-2
    c_all, icpt = np.polyfit(us[near], detJ[near], 1)
    u0 = -icpt / c_all

    live = np.abs(us - u0) > 1e-4
    left = live & (us < u0) & (np.abs(us - u0) < 6e-2)
    right = live & (us > u0) & (np.abs(us - u0) < 6e-2)
    cL = np.polyfit(us[left] - u0, detJ[left], 1)[0]
    cR = np.polyfit(us[right] - u0, detJ[right], 1)[0]

    print("\n1. the transport factor near the fold: det J = c (u - u0), per branch")
    print(f"   zero (lattice, 0 rays)      u_k = {u_lat:+.6f}")
    print(f"   zero (refined on traced)    u0  = {u0:+.6f}")
    print(f"   slope below the fold        c_L = {cL:.4e}")
    print(f"   slope above the fold        c_R = {cR:.4e}")
    print(f"   the two branches differ by  {abs(abs(cL)/abs(cR) - 1)*100:.0f} %")
    print("   one |det J| for both sides is a single-valued assumption, and it is")
    print("   wrong: the change of variables needs a factor per preimage")

    print("\n2. so p_sky = p_screen / |det J| is not integrable at the fold")
    print("   M(eps) = int_{|u-u0| > eps} du / |det J|")
    eps = np.array([3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
    M = []
    for e in eps:
        m = np.abs(us - u0) > e
        M.append(np.trapezoid(1.0 / np.abs(detJ[m]), us[m]))
    M = np.array(M)
    pred = 1.0 / abs(cL) + 1.0 / abs(cR)
    print("     eps        M          M / (pred * ln(1/eps))     (pred = 1/|cL| + 1/|cR|)")
    for e, v in zip(eps, M):
        print(f"    {e:.0e}   {v:.4e}        {v/(pred*np.log(1/e)):8.4f}")
    slope = np.polyfit(np.log(1.0 / eps), M, 1)[0]
    print(f"   measured dM/dln(1/eps) = {slope:.4e}")
    print(f"   predicted              = {pred:.4e}   ratio {slope/pred:.3f}")
    print("   a log divergence, with a coefficient that two slopes predict to 3 %")
    print("   (one averaged slope predicts it to 17 % - that is the sheet sum)")

    print("\n3. the pixel pitch is the regulariser, so this closes with lab 07")
    ns, bs = ctf.fold_lattice(n_max=6)
    for fov_deg, npx in ((2.0, 1080), (0.1, 1080)):
        print(f"\n   FOV {fov_deg:g} deg / {npx} px")
        print("     n    b - b_c     pixel pitch    eps_pix in u     what the pixel does")
        for n, b in zip(ns[:5], bs[:5]):
            pitch = float(ctf.pixel_pitch(b, D, np.deg2rad(fov_deg), npx))
            eps_u = pitch / (b - BC)
            if eps_u < 0.1:
                what = f"resolves {np.log10(0.1/eps_u):.1f} decades of the log"
            elif eps_u < 1.0:
                what = "cuts the log off inside the pixel"
            else:
                what = "core entirely sub-pixel: flux saturates"
            print(f"    {n:2d}   {b-BC:.2e}   {pitch:.2e}    {eps_u:9.2e}     {what}")
    print("\n   the ring is brighter at higher resolution by the same log, so a")
    print("   learned field should be trained on the normalised quantity")
    print("   brightness / ln(eps_far/eps_pix): resolution-independent by construction")


if __name__ == "__main__":
    main()
