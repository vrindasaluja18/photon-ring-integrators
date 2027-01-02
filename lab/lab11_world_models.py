"""Lab 11 - the same certificates, on the failure modes of a world model.

Three maps that are not astrophysics, each run through `limence.certificate`:

  A  a rollout as a function of one physical parameter
     the parameter is not identifiable from the endpoint: two values give the same
     short rollout, and near the maximum neither is above the sampling scale

  B  a scene family that trades depth against albedo
     the image is identical for every member, so det J is zero over an interval:
     a continuum of explanations, which is not a fold and has no count

  C  a height field seen at a grazing angle
     the image coordinate folds where the surface turns away: two branches, and a
     fold that a sampler at the given pitch cannot see

Run: PYTHONPATH=src python lab/lab11_world_models.py
"""

from __future__ import annotations

import numpy as np

from limence import certificate as C

# ---------------------------------------------------------------- A: parameter ambiguity
THETA0 = 1.0


def rollout_endpoint(p):
    """Endpoint of a short rollout. Two parameters map to the same endpoint."""
    return -(p[:, 0] - THETA0) ** 2


def d_rollout_endpoint(p):
    return -2.0 * (p[:, 0] - THETA0)


# ---------------------------------------------------------------- B: depth against albedo
D0 = 2.0


def same_image_family(d):
    """Depth sweep along the family albedo = (d / D0)^2, with inverse-square falloff.

    Every member of the family produces the same pixel value: albedo / depth^2 is
    constant. This is the shape-radiance trade-off in one line.
    """
    return np.full(len(d), 1.0)


# ---------------------------------------------------------------- C: grazing height field
THETA = np.deg2rad(30.0)


def height(x):
    return 0.35 * np.sin(1.3 * x) + 0.12 * np.sin(3.1 * x)


def height_prime(x):
    return 0.35 * 1.3 * np.cos(1.3 * x) + 0.12 * 3.1 * np.cos(3.1 * x)


def image_coord(x):
    return height(x) * np.cos(THETA) - x * np.sin(THETA)


def d_image_coord(x):
    return height_prime(x) * np.cos(THETA) - np.sin(THETA)


def main():
    print("A. rollout endpoint vs one physical parameter")
    m = C.Map(rollout_endpoint, lo=-1.0, hi=3.0, jac=d_rollout_endpoint, name="rollout")
    xs = np.linspace(-1.0, 3.0, 401)
    cert = C.certify_sweep(m, xs, value=-0.25, pitch=0.05)
    print("  ", C.audit(cert))
    print(f"   fold at p = {cert.folds[0]:.6f} (exact {THETA0})")
    pre = xs[np.argmin(np.abs(rollout_endpoint(xs.reshape(-1, 1)) + 0.25))]
    print(f"   two parameters give the same endpoint: "
          f"{THETA0 - 0.5:.4f} and {THETA0 + 0.5:.4f}, endpoint "
          f"{float(rollout_endpoint(np.array([[THETA0 - 0.5]]))[0]):.4f}")
    print(f"   blind rows (separation below one sample): {int(cert.blind.sum())}")
    print(f"   the blind window is |p - {THETA0}| < {np.sqrt(0.05 / 2.0):.4f}")

    print("\nB. depth against albedo, on a family with the same image")
    mb = C.Map(same_image_family, lo=0.5, hi=4.0, name="depth-albedo")
    certb = C.certify_sweep(mb, np.linspace(0.5, 4.0, 201), value=1.0, pitch=0.05)
    print("  ", C.audit(certb))
    print(f"   folds: {len(certb.folds)}   singular rows: {int(certb.singular.sum())} of "
          f"{len(certb)}   counts resolved: {int((certb.count != -1).sum())} "
          f"(a continuum has no count)")
    print("   every depth explains the pixel, so no count exists - and the audit says so")

    print("\nC. height field at a grazing angle")
    mc = C.Map(image_coord, lo=-3.0, hi=3.0, jac=d_image_coord, name="grazing")
    xsc = np.linspace(-3.0, 3.0, 1201)
    certc = C.certify_sweep(mc, xsc, value=float(image_coord(np.array([[0.4]])).ravel()[0]), pitch=0.01)
    print("  ", C.audit(certc))
    print(f"   fold positions: {np.round(certc.folds, 4)}")
    print(f"   branches of that image value: {int(certc.count[0])}")
    print(f"   blind rows: {int(certc.blind.sum())}")

    print("\nSummary")
    for cert in (cert, certb, certc):
        a = C.audit(cert)
        print(f"   {cert.name:14s} folds {len(a.folds):3d}  max sheet {a.max_sheet}  "
              f"blind {a.n_blind:3d}  singular {a.n_singular:4d}  "
              f"counts unresolved {a.n_count_unresolved}")


if __name__ == "__main__":
    main()
