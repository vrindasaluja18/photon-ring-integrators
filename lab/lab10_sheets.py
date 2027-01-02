"""Lab 10 - is the sheet claim true?

`src/limence/sheets.py` claims the screen splits into sheets, one per image of the sky,
and that the sheet index is the number of folds crossed walking inward. The test is
whether the screen-to-sky map is many-to-one: if several screen positions land on one
sky direction, the sheets are its fibres, and the claim holds.

Why a 1-D scan settles a 2-D question. The lens is spherically symmetric, so a screen
point at radius `b` and azimuth `phi` lands at angle `sky_angle(b)` from the optical
axis, signed in the half-plane through `phi`. A target at angle `beta` is reached when
that angle is `+beta` (own azimuth) or `-beta` (opposite azimuth), modulo a full turn:

    sky_angle(b) = +- beta  (mod 2 pi).

One equation in one unknown, so the multiplicity of the 2-D map is the multiplicity of
this 1-D equation.

Run: PYTHONPATH=src python lab/lab10_sheets.py
"""

from __future__ import annotations

import numpy as np

from limence import certify, geodesic as g, sheets, tangent


def trace(theta, D=800.0, dt=0.05, lam_max=4.0e5):
    """Pinhole ray at screen angle theta -> path, start velocity, end velocity.

    Written here, not imported, so the experiment does not assume what it tests.
    """
    x, v = g.initial_conditions_pinhole(theta, D)
    v0 = v.copy()
    h, _ = g.conserved(x, v)
    P = [x.copy()]
    lam = 0.0
    while not g._stop(x, v, D, g.R_HORIZON) and lam < lam_max:
        k1x, k1v = v, g.accel(x, h)
        k2x, k2v = v + 0.5 * dt * k1v, g.accel(x + 0.5 * dt * k1x, h)
        k3x, k3v = v + 0.5 * dt * k2v, g.accel(x + 0.5 * dt * k2x, h)
        k4x, k4v = v + dt * k3v, g.accel(x + dt * k3x, h)
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        P.append(x.copy())
        lam += dt
    return np.array(P), v0, v


def main():
    print("1. the forward map")
    bs = g.B_CRIT * (1.0 + np.geomspace(1e-9, 14.0 / g.B_CRIT - 1.0, 400))
    psi = sheets.sky_angle(bs)
    print(f"   sky_angle over b in [{bs[0]:.6f}, {bs[-1]:.2f}]: "
          f"{psi[0]:.3f} -> {psi[-1]:.4f} rad")
    print(f"   monotone rising: {bool(np.all(np.diff(psi) > 0))}")

    worst = 0.0
    for b in g.B_CRIT * (1 + np.geomspace(1e-6, 1.5, 10)):
        P, v0, v = trace(np.arcsin(b / 800.0))
        traced = float(np.arctan2(v[1], v[0]))
        worst = max(worst, abs(np.mod(traced - float(sheets.sky_angle(b)) + np.pi,
                                      2 * np.pi) - np.pi))
    print(f"   traced final direction vs sky_angle (dt=0.05): max |err| = {worst:.2e} rad")

    print("\n2. many-to-one: how many screen positions see one sky direction?")
    for beta in [0.005, 0.010, 0.050, 0.200]:
        b, sheet, same = sheets.preimages(beta, b_hi=60.0)
        sides = "".join("s" if s else "o" for s in same)
        print(f"   beta={beta:5.3f} rad -> {len(b)} preimages, sheets "
              f"{list(sheet)}, azimuth {sides}")

    print("\n3. each preimage, checked against a traced ray")
    for beta in [0.005, 0.050]:
        b, sheet, same = sheets.preimages(beta, b_hi=60.0)
        for bi, si, sa in zip(b, sheet, same):
            P, v0, v = trace(np.arcsin(bi / 800.0))
            traced = float(np.arctan2(v[1], v[0]))
            want = beta if sa else -beta
            err = np.mod(traced - want + np.pi, 2 * np.pi) - np.pi
            print(f"   beta={beta:5.3f}  b={bi:.7f}  sheet={si}  traced={traced:+.4f}"
                  f"  want={want:+.4f}  err={err:+.1e}")

    print("\n4. the sheet index two ways")
    bs = np.linspace(5.30, 14.0, 2000)
    alpha = certify.turning(bs) - np.pi
    wind = np.floor(alpha / np.pi).astype(int)
    det = tangent.ray_differential_many(bs)
    lab = sheets.sheet_labels(det["detJ"])
    agree = int(np.sum(lab == wind))
    print(f"   winding index vs det J sign flips, {len(bs)} radii on [5.30, 14]: "
          f"{agree}/{len(bs)} agree")
    if agree < len(bs):
        i = int(np.where(lab != wind)[0][0])
        print(f"   the one that does not: b={bs[i]:.6f}, detJ={det['detJ'][i]:.3e}")
    inner = g.B_CRIT * (1 + np.geomspace(1e-9, 1e-2, 800))
    det_in = tangent.ray_differential_many(inner)
    print(f"   inner region: winding reaches sheet {int(np.floor((certify.turning(inner)-np.pi).max()/np.pi))}, "
          f"det J labels reach sheet {int(sheets.sheet_labels(det_in['detJ']).max())}, "
          f"detJ saturates at {det_in['detJ'][0]:.3e}")

    print("\n5. accumulation at the critical curve")
    for frac in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
        b = g.B_CRIT * (1 + frac)
        a = float(certify.turning(b) - np.pi)
        n = len(sheets.preimages(0.005, b_hi=60.0, b_lo=b)[0])
        print(f"   b = b_c(1+{frac:.0e})  swept = {a/np.pi:5.2f} half-turns"
              f"  ->  {n} images of a 0.005 rad source")


if __name__ == "__main__":
    main()
