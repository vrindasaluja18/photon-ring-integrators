"""Lab 09 - the same five certificates, in a domain that is not astrophysics.

The black hole is instance #1. This lab runs instance #2 - a height field seen
at a grazing angle, which is the structure behind layered depth, occlusion
layers and any oblique projection - through the same functions in
`limence.certify_map`, and prints the two side by side.

The point is not that the maths is "similar". It is that the same five
questions have the same answers, computed the same way, and that the two
instances differ in exactly one bit: whether the count changes at a critical
point of the map (a turning point) or at a multiple of a period (a level
crossing). That bit decides whether a new branch opens alone or in a pair.

Run:  python lab/lab09_two_instances.py       (about 5 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from limence import certify_map as cm
from limence import certify as ctf

THETA = np.deg2rad(30.0)          # grazing angle, measured from the surface


def height(x):
    return 0.35 * np.sin(1.3 * x) + 0.12 * np.sin(3.1 * x)


def height_prime(x):
    return 0.35 * 1.3 * np.cos(1.3 * x) + 0.12 * 3.1 * np.cos(3.1 * x)


def image_coord(x):
    """Where the surface point x lands in the image (orthographic projection)."""
    return height(x) * np.cos(THETA) - x * np.sin(THETA)


def image_coord_prime(x):
    return height_prime(x) * np.cos(THETA) - np.sin(THETA)


def instance_surface(x_lo=-0.5, x_hi=12.0):
    print("=" * 76)
    print("instnce #2 - a height field at a grazing angle (no physics, no camera)")
    print("=" * 76)
    print("   s(x) = h(x) cos(th) - x sin(th)      the image coordinate of surface point x")
    print("   s'(x) = h'(x) cos(th) - sin(th)      det J = dx/ds = 1/s'")
    print(f"   folds where h'(x) = tan(th) = {np.tan(THETA):.4f}\n")

    crits = cm.critical_points(image_coord_prime, x_lo, x_hi)
    print(f"   turning points found by sign change: {len(crits)}")
    print("     x_k       s_k        s''(x_k)     order    branches at s_k + 1e-3")
    for xk in crits:
        sk = image_coord(xk)
        # second derivative by central difference
        h = 1e-5
        s2 = (image_coord(xk + h) - 2 * sk + image_coord(xk - h)) / h**2
        order = cm.local_order(image_coord, xk, span=1e-3)
        nb = cm.branch_count(image_coord, sk + 1e-3, crits, x_lo, x_hi)
        print(f"    {xk:7.4f}  {sk:9.4f}   {s2:10.3f}   {order:6.3f}      {nb}")

    s_cover = image_coord(np.linspace(x_lo, x_hi, 4001))
    s_vals = np.linspace(s_cover.min(), s_cover.max(), 20000)
    counts = np.array([cm.branch_count(image_coord, v, crits, x_lo, x_hi) for v in s_vals])
    hist = {int(c): int(np.sum(counts == c)) for c in np.unique(counts)}
    print(f"\n   branch count over the image: min {counts.min()}  max {counts.max()}")
    print("     " + "   ".join(f"{c} branch{'es' if c != 1 else ''}: {100.0*k/len(counts):.2f} %"
                               for c, k in hist.items()))

    # observability: two branches merge quadratically, so their separation in x
    # goes like sqrt(ds), and the pixel pitch sets the smallest visible ds
    xk = crits[0]
    h = 1e-5
    s2 = abs((image_coord(xk + h) - 2 * image_coord(xk) + image_coord(xk - h)) / h**2)
    pitch = 2.5e-2
    ds_min = 0.5 * s2 * pitch**2
    print(f"\n   a pixel of {pitch:.1e} in s resolves the pair only for "
          f"ds > {ds_min:.2e}")
    print(f"   below that the two branches are inside one pixel: the fold is an")
    print(f"   inequality, not a hard example - the same statement as lab 06")

    # transport: brightness = emission / |det J|, and here |det J| -> inf
    ds = np.linspace(1e-4, 1e-1, 400)
    detJ = 1.0 / np.sqrt(2.0 * ds / s2)
    print(f"\n   transport: |det J| falls from {detJ[0]:.2e} to {detJ[-1]:.2e} as the")
    print(f"   pair separates, so the surface is seen edge-on: brightness -> 0 at the")
    print(f"   fold, where instance #1 has brightness -> inf. Same formula, opposite")
    print(f"   limit, and the certificate is what tells you which one you have.\n")


def instance_black_hole():
    print("=" * 76)
    print("instnce #1 - the black hole (limence.certify), same five questions")
    print("=" * 76)
    ns, bs = ctf.fold_lattice(n_max=4)
    print("   fold      b_k        Phi(b_k)/pi      order of Phi at b_k")
    for n, b in zip(ns, bs):
        turn = float(ctf.turning(b))
        order = cm.local_order(lambda bb: float(ctf.turning(bb)), b, span=1e-6)
        print(f"    {n:2d}   {b:9.6f}   {turn/np.pi:10.5f}      {order:6.3f}")
    print("\n   the count here is floor(Phi/pi): a periodic target, so the branch")
    print("   opens alone (order 1) at each multiple of pi. Instance #2 folds at a")
    print("   critical point instead, so branches open in pairs (order 2).\n")


def summary():
    print("=" * 76)
    print("the same five certificates, two mechanisms")
    print("=" * 76)
    rows = [
        ("count", "floor(Phi/pi)", "branches of s(x)", "integer, both"),
        ("critical set", "Phi(b) = n pi", "s'(x) = 0", "bracketed root"),
        ("order", "1 (level cross)", "2 (turning point)", "decides pair or single"),
        ("observability", "e^-npi vs pixel", "sqrt(ds) vs pixel", "inequality"),
        ("transport", "|det J| -> 0", "|det J| -> inf", "same formula"),
    ]
    print(f"   {'certificate':<14}{'instance #1':<20}{'instance #2':<22}{'what it is'}")
    for r in rows:
        print(f"   {r[0]:<14}{r[1]:<20}{r[2]:<22}{r[3]}")
    print("\n   a model is admissible only where the first, fourth and fifth are")
    print("   trivial: one branch, above the pixel, finite Jacobian. Everwhere else")
    print("   the map decides, and the decision is computable before training.\n")


if __name__ == "__main__":
    instance_surface()
    instance_black_hole()
    summary()
