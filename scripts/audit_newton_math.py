"""Independent verification of newton's mass-property mathematics.

Every formula below is transcribed from newton-physics/newton at main
(`newton/_src/geometry/inertia.py`, `newton/_src/math/spatial.py`) and checked
two ways:

    closed form   an independent restatement of the textbook result
    Monte Carlo   sampling the actual solid, knowing no formula at all

Monte Carlo is the referee: if the transcription and the textbook agree with each
other but both disagree with the solid, the textbook was misremembered.
"""

from __future__ import annotations

import numpy as np

rng = np.random.default_rng(0)
N = 400_000


# ---------------------------------------------------------------- newton ports

def w_sphere(density, r):
    v = 4.0 / 3.0 * np.pi * r**3
    m = density * v
    ia = 2.0 / 5.0 * m * r * r
    return m, np.zeros(3), np.diag([ia, ia, ia])


def w_capsule(density, r, half_height):
    h = 2.0 * half_height
    ms = density * (4.0 / 3.0) * np.pi * r**3
    mc = density * np.pi * r * r * h
    m = ms + mc
    ia = mc * (0.25 * r * r + h * h / 12.0) + ms * (0.4 * r * r + 0.375 * r * h + 0.25 * h * h)
    ib = (mc * 0.5 + ms * 0.4) * r * r
    return m, np.zeros(3), np.diag([ia, ia, ib])


def w_cylinder(density, r, half_height):
    h = 2.0 * half_height
    m = density * np.pi * r * r * h
    ir = m * (3.0 * r * r + h * h) / 12.0
    iax = 0.5 * m * r * r
    return m, np.zeros(3), np.diag([ir, ir, iax])


def w_cone(density, r, half_height):
    h = 2.0 * half_height
    m = density * np.pi * r * r * h / 3.0
    com = np.array([0.0, 0.0, -h / 4.0])
    ia = 3 / 20 * m * r * r + 3 / 80 * m * h * h
    ib = 3 / 10 * m * r * r
    return m, com, np.diag([ia, ia, ib])


def w_ellipsoid(density, rx, ry, rz):
    v = (4.0 / 3.0) * np.pi * rx * ry * rz
    m = density * v
    return m, np.zeros(3), np.diag([m * (ry**2 + rz**2) / 5, m * (rx**2 + rz**2) / 5,
                                    m * (rx**2 + ry**2) / 5])


def w_box(density, hx, hy, hz):
    v = 8.0 * hx * hy * hz
    m = density * v
    return m, np.zeros(3), np.diag([m * (hy**2 + hz**2) / 3, m * (hx**2 + hz**2) / 3,
                                    m * (hx**2 + hy**2) / 3])


def mesh_integral(vertices, faces):
    """newton's triangle_inertia, summed, then moved to the centre of mass."""
    vol = 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for i, j, k in faces:
        v0, v1, v2 = vertices[i], vertices[j], vertices[k]
        v = np.dot(v0, np.cross(v1, v2)) / 6.0
        vol += v
        first += v * (v0 + v1 + v2) / 4.0
        o = [np.outer(a, b) for a in (v0, v1, v2) for b in (v0, v1, v2)]
        second += (v / 10.0) * (o[0] + o[4] + o[8])
        second += (v / 20.0) * (o[1] + o[3] + o[2] + o[6] + o[5] + o[7])
    if vol < 0:
        vol, first, second = -vol, -first, -second
    com = first / vol
    i_ref = np.trace(second) * np.eye(3) - second
    return vol, com, i_ref - vol * ((com @ com) * np.eye(3) - np.outer(com, com))


def displacement_sq(start, end, com, inertia, mass):
    """newton's material_displacement_sq."""
    a, b = start[0], end[0]
    delta = np.asarray(end[1]) - np.asarray(start[1])
    delta = delta + b @ com - a @ com
    q = mat_to_quat(a.T @ b)                       # relative rotation, as warp sees it
    chord = 2.0 * np.array(q[1:])                  # 2 sin(theta/2) * axis
    return float(delta @ delta + np.dot(chord, inertia @ chord) / mass)


def mat_to_quat(R):
    """Rotation matrix -> (w, x, y, z), the way warp stores a quaternion."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                      (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------- referees

def mc_inertia(sampler, lo, hi, n=N):
    pts = []
    while sum(len(p) for p in pts) < n:
        p = rng.uniform(lo, hi, size=(4 * n, 3))
        pts.append(sampler(p))
    p = np.vstack(pts)[:n]
    vol_box = np.prod(np.array(hi) - np.array(lo))
    # volume and inertia from the accepted fraction
    frac = len(p) / (n)          # accepted / drawn  (sampler already filtered)
    del frac
    m = len(p)
    com = p.mean(0)
    q = p - com
    inertia = (np.sum((q * q).sum(1)) * np.eye(3) - q.T @ q) / m
    return com, inertia


def inside_sphere(p, r):
    return p[np.linalg.norm(p, axis=1) < r]


def inside_capsule(p, r, hh):
    z = p[:, 2]
    core = (np.abs(z) <= hh) & (np.linalg.norm(p[:, :2], axis=1) < r)
    cap = np.zeros(len(p), bool)
    for s in (1, -1):
        m = z * s > hh
        d = p[m] - np.array([0, 0, s * hh])
        cap[m] = np.linalg.norm(d, axis=1) < r
    return p[core | cap]


def inside_cone(p, r, hh):
    z = p[:, 2]
    t = (z + hh) / (2 * hh)            # 0 at z=-hh (base), 1 at apex
    ok = (t >= 0) & (t <= 1)
    return p[ok & (np.linalg.norm(p[ok, :2], axis=1) < r * (1 - t[ok]))]


def inside_cylinder(p, r, hh):
    return p[(np.abs(p[:, 2]) <= hh) & (np.linalg.norm(p[:, :2], axis=1) < r)]


def inside_ellipsoid(p, rx, ry, rz):
    return p[((p[:, 0] / rx) ** 2 + (p[:, 1] / ry) ** 2 + (p[:, 2] / rz) ** 2) < 1]


def inside_box(p, hx, hy, hz):
    return p[(np.abs(p[:, 0]) < hx) & (np.abs(p[:, 1]) < hy) & (np.abs(p[:, 2]) < hz)]


def inside_torus(p, R, r):
    q = np.hypot(p[:, 0], p[:, 1]) - R
    return p[np.hypot(q, p[:, 2]) < r]


def mc_mass(sampler, lo, hi, n=N):
    """mass = density * volume, estimated from the acceptance fraction."""
    box = rng.uniform(lo, hi, size=(n, 3))
    acc = sampler(box)
    vol_box = float(np.prod(np.array(hi) - np.array(lo)))
    vol = vol_box * len(acc) / n
    m = len(acc)
    com = acc.mean(0)
    q = acc - com
    inertia = (np.sum((q * q).sum(1)) * np.eye(3) - q.T @ q) / m * vol
    return vol, com, inertia


def rel(a, b, scale=None):
    """Error relative to the size of the quantity, not to each component."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    s = scale if scale is not None else max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-30)
    return float(np.max(np.abs(a - b)) / s)


def main():
    print("| shape | quantity | newton | Monte Carlo | rel. error |")
    print("|---|---|---|---|---|")

    cases = [
        ("sphere r=0.5", lambda d: w_sphere(d, 0.5),
         lambda p: inside_sphere(p, 0.5), [-0.5] * 3, [0.5] * 3),
        ("cylinder r=.5 h=1", lambda d: w_cylinder(d, 0.5, 0.5),
         lambda p: inside_cylinder(p, 0.5, 0.5), [-0.5] * 3, [0.5] * 3),
        ("capsule r=.3 hh=.4", lambda d: w_capsule(d, 0.3, 0.4),
         lambda p: inside_capsule(p, 0.3, 0.4), [-0.7] * 2 + [-0.7], [0.7] * 3),
        ("cone r=.5 h=1", lambda d: w_cone(d, 0.5, 0.5),
         lambda p: inside_cone(p, 0.5, 0.5), [-0.5] * 3, [0.5] * 3),
        ("ellipsoid .3/.5/.7", lambda d: w_ellipsoid(d, 0.3, 0.5, 0.7),
         lambda p: inside_ellipsoid(p, 0.3, 0.5, 0.7), [-0.7] * 3, [0.7] * 3),
        ("box .5/0.4/0.3", lambda d: w_box(d, 0.5, 0.4, 0.3),
         lambda p: inside_box(p, 0.5, 0.4, 0.3), [-0.5] * 3, [0.5] * 3),
    ]
    for name, f, sampler, lo, hi in cases:
        m, c, I = f(1.0)
        vol, com, I_mc = mc_mass(sampler, lo, hi)
        print(f"| {name} | volume | {m:.6f} | {vol:.6f} | {rel(m, vol):.2e} |")
        print(f"| | centre | {np.round(c, 6)} | {np.round(com, 6)} | "
              f"{rel(c, com, np.max(np.abs(np.array(hi)))):.2e} |")
        print(f"| | inertia | {np.round(np.diag(I), 6)} | {np.round(np.diag(I_mc), 6)} | "
              f"{rel(np.diag(I), np.diag(I_mc)):.2e} |")

    # mesh path: a torus, which is what a convex hull would destroy
    from limence import shape as sh
    V, F = sh.torus_mesh(0.6, 0.25, 48, 24)
    vol, com, I = mesh_integral(V, F)
    vol_mc, com_mc, I_mc = mc_mass(lambda p: inside_torus(p, 0.6, 0.25),
                                   [-0.9] * 3, [0.9] * 3)
    print(f"| torus mesh | volume | {vol:.6f} | {vol_mc:.6f} | {rel(vol, vol_mc):.2e} |")
    print(f"| | inertia | {np.round(np.diag(I), 6)} | {np.round(np.diag(I_mc), 6)} | "
          f"{rel(I, I_mc):.2e} |")

    # material_displacement_sq: is the full tensor needed, or would a scalar do?
    hx, hy, hz = 0.5, 0.2, 0.1
    m, c, I = w_box(1.0, hx, hy, hz)
    ang = 0.9
    ca, sa = np.cos(ang), np.sin(ang)
    Ra = np.eye(3)
    Rb = np.array(["placeholder"])
    Rb = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    start = (Ra, np.zeros(3))
    end = (Rb, np.array([0.1, -0.05, 0.2]))

    exact = displacement_sq(start, end, np.zeros(3), I, m)

    # referee: sample material points and average the true displacement
    p = rng.uniform([-hx, -hy, -hz], [hx, hy, hz], size=(200_000, 3))
    d1 = p @ Ra.T + start[1]
    d2 = p @ Rb.T + end[1]
    mc = float(np.mean(np.sum((d2 - d1) ** 2, axis=1)))

    # what a scalar-inertia shortcut would give (mean inertia, isotropic)
    i_mean = np.trace(I) / 3.0
    scalar = displacement_sq(start, end, np.zeros(3), np.eye(3) * i_mean, m)
    print(f"| box, rigid move | displacement^2 | {exact:.8f} | {mc:.8f} | "
          f"{rel(exact, mc):.2e} |")
    print(f"| | same, isotropic I | {scalar:.8f} | {mc:.8f} | {rel(scalar, mc):.2e} |")


def winding_experiment():
    """What newton does when a mesh has mixed winding.

    The divergence-theorem integral is only valid for a consistently oriented,
    closed surface. newton checks the *sign of the total* volume and flips it if
    negative, which is correct for a uniformly inverted mesh and silent for a
    partly inverted one. The invariant that separates the two cases:

        |sum of signed tetra volumes|  vs  sum of |signed tetra volumes|

    equality holds iff the winding is consistent.
    """
    from limence import shape as sh
    V, F = sh.torus_mesh(0.6, 0.25, 48, 24)
    v_clean, _, I_clean = mesh_integral(V, F)

    print("\n| flipped triangles | volume | |det| invariant | inertia error | warning |")
    print("|---|---|---|---|---|")
    for frac in (0.0, 0.001, 0.01, 0.05, 0.2, 0.5):
        Ff = F.copy()
        k = int(round(frac * len(F)))
        if k:
            idx = rng.choice(len(F), size=k, replace=False)
            Ff[idx] = Ff[idx][:, ::-1]
        vol, _, I = mesh_integral(V, Ff)
        signed = []
        for i, j, l in Ff:
            signed.append(np.dot(V[i], np.cross(V[j], V[l])) / 6.0)
        signed = np.array(signed)
        inv = abs(signed.sum()) / np.abs(signed).sum()
        err = rel(np.diag(I), np.diag(I_clean))
        print(f"| {100*frac:.1f}% | {vol:.6f} | {inv:.6f} | {err:.2e} | none |")


if __name__ == "__main__":
    main()
    winding_experiment()
