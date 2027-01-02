"""Gaussians -> physics: what survives the conversion, and what does not.

A Gaussian scene is a rendering primitive: means, covariances, opacities, colours.
A physics engine needs something else entirely - closed geometry it can collide
with, mass, centre of mass, an inertia tensor, friction. This module does the
conversion and, more importantly, measures what it costs.

Three representations of the same object are compared throughout:

    analytic   the primitive the engine has natively (box, cylinder, ...)
    hull       the convex hull of the reconstructed points - what a mesh geom is
    obb        an oriented bounding box fit to those points - what "just use a box"
               actually does

Mass properties are computed by exact polyhedron integration (signed tetrahedra),
not by sampling, so the errors reported are the conversion's, not the estimator's.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

__all__ = [
    "gaussian_scene", "sample_scene", "polyhedron_properties", "hull_properties",
    "obb_properties", "cube_mesh", "cylinder_mesh", "torus_mesh",
]


# ---------------------------------------------------------------- scenes

def gaussian_scene(points, sigma_frac=0.05, scale=1.0):
    """Turn a surface point cloud into a Gaussian scene, as a splatter would.

    Each point becomes an isotropic Gaussian whose radius is `sigma_frac` of the
    object's half-extent. This is the shape of the object a 3DGS pipeline hands
    you: no surface, no inside, no mass.
    """
    pts = np.asarray(points, float)
    ext = np.max(np.linalg.norm(pts - pts.mean(0), axis=1))
    sig = sigma_frac * ext * scale
    covs = np.repeat(np.eye(3)[None] * sig**2, len(pts), axis=0)
    return dict(means=pts, covs=covs, sigma=sig)


def sample_scene(scene, iso=2.0, n_per=40, seed=0):
    """Sample the Gaussian scene at `iso` standard deviations.

    `iso` is the free parameter nobody reports: a splat at 1 sigma is 27x smaller
    in volume than the same splat at 3 sigma. It is the reconstruction's only
    handle on physical scale, and it is usually chosen by eye.
    """
    rng = np.random.default_rng(seed)
    out = []
    for mu, cov in zip(scene["means"], scene["covs"]):
        L = np.linalg.cholesky(cov) * iso
        out.append(mu + rng.standard_normal((n_per, 3)) @ L.T)
    return np.vstack(out)


# ------------------------------------------------------- mass properties

def polyhedron_properties(vertices, faces, density=1.0):
    """Exact volume, centre of mass and inertia of a closed polyhedron.

    Signed tetrahedra from an interior point; second moments by the closed form
    C_tet = (V/20)(sum p p^T + (sum p)(sum p)^T).
    """
    V = np.asarray(vertices, float)
    F = np.asarray(faces, int)
    c = V.mean(0)
    P = V - c

    vol = 0.0
    com_acc = np.zeros(3)
    C_acc = np.zeros((3, 3))
    for i, j, k in F:
        a, b, d = P[i], P[j], P[k]
        v6 = np.dot(a, np.cross(b, d))
        v = v6 / 6.0
        vol += v
        com_acc += v * (a + b + d) / 4.0
        S = a + b + d
        C_acc += (v / 20.0) * (np.outer(a, a) + np.outer(b, b) + np.outer(d, d)
                               + np.outer(S, S))

    if vol < 0:  # inconsistent winding: flip everything
        vol, com_acc, C_acc = -vol, -com_acc, -C_acc
    com = com_acc / vol
    C_com = C_acc - vol * np.outer(com, com)
    inertia = np.trace(C_com) * np.eye(3) - C_com
    return dict(volume=float(vol), mass=float(density * vol),
                com=com + c, inertia=density * inertia,
                inertia_eig=np.sort(np.linalg.eigvalsh(inertia * density)))


def _outward(points, simplices):
    """Orient triangles outward. QHull's simplex order is not guaranteed, and one
    inward triangle is enough to make the volume meaningless."""
    c = np.asarray(points, float).mean(0)
    F = np.array(simplices, int).copy()
    for k, (i, j, l) in enumerate(F):
        a, b, d = points[i] - c, points[j] - c, points[l] - c
        if np.dot(a, np.cross(b, d)) < 0.0:
            F[k] = (i, l, j)
    return F


def hull_properties(points, density=1.0):
    pts = np.asarray(points, float)
    h = ConvexHull(pts)
    props = polyhedron_properties(pts, _outward(pts, h.simplices), density)
    props["hull"] = h
    props["n_points"] = len(points)
    return props


def obb_properties(points, density=1.0):
    """Minimum-volume oriented box: the "just use a box" baseline, done properly.

    A PCA box is ill-conditioned on symmetric clouds - eight cube corners have an
    isotropic covariance, so the axes are arbitrary and the volume can be 2x the
    truth. The classic result is that the minimum-volume box has a face flush with
    a face of the convex hull, so those normals are the candidate orientations.
    """
    pts = np.asarray(points, float)
    normals = ConvexHull(pts).equations[:, :3]
    best = None
    for n in normals:
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(n, a)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        R = np.stack([e1, e2, n])
        local = pts @ R.T
        lo, hi = local.min(0), local.max(0)
        ext = hi - lo
        vol = float(np.prod(ext))
        if best is None or vol < best[0]:
            best = (vol, R, lo, hi, ext)
    vol, R, lo, hi, ext = best
    inertia_local = np.diag([ext[1]**2 + ext[2]**2, ext[0]**2 + ext[2]**2,
                             ext[0]**2 + ext[1]**2]) * vol / 12.0
    com_local = 0.5 * (lo + hi)
    return dict(volume=vol, mass=density * vol,
                com=com_local @ R,
                inertia=density * R.T @ inertia_local @ R,
                inertia_eig=np.sort(np.linalg.eigvalsh(inertia_local * density)),
                extent=ext)


# ------------------------------------------------------------- meshes

def cube_mesh(a=1.0, n=0):
    v = np.array([[x, y, z] for x in (-a/2, a/2) for y in (-a/2, a/2) for z in (-a/2, a/2)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                  [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def cylinder_mesh(r=0.5, h=1.0, nu=48, nv=12):
    u = np.linspace(0, 2*np.pi, nu, endpoint=False)
    z = np.linspace(-h/2, h/2, nv)
    verts = [np.stack([r*np.cos(u), r*np.sin(u), np.full_like(u, zz)], 1) for zz in z]
    V = np.vstack(verts)
    F = []
    for j in range(nv-1):
        for i in range(nu):
            a = j*nu + i
            b = j*nu + (i+1) % nu
            F.append([a, b, b+nu])
            F.append([a, b+nu, a+nu])
    c0 = len(V); V = np.vstack([V, [0, 0, -h/2]])
    c1 = len(V); V = np.vstack([V, [0, 0, h/2]])
    for i in range(nu):
        F.append([c0, (i+1) % nu, i])
        F.append([c1, (nv-1)*nu + i, (nv-1)*nu + (i+1) % nu])
    return V, np.array(F)


def torus_mesh(R=0.6, r=0.25, nu=48, nv=24):
    u = np.linspace(0, 2*np.pi, nu, endpoint=False)
    v = np.linspace(0, 2*np.pi, nv, endpoint=False)
    V = []
    for uu in u:
        for vv in v:
            V.append([(R + r*np.cos(vv))*np.cos(uu),
                      (R + r*np.cos(vv))*np.sin(uu),
                      r*np.sin(vv)])
    V = np.array(V)
    F = []
    for i in range(nu):
        for j in range(nv):
            a = i*nv + j
            b = i*nv + (j+1) % nv
            c = ((i+1) % nu)*nv + (j+1) % nv
            d = ((i+1) % nu)*nv + j
            F.append([a, b, c])
            F.append([a, c, d])
    return V, np.array(F)


def write_obj(path, vertices, faces):
    with open(path, "w") as fh:
        for v in vertices:
            fh.write("v %.10f %.10f %.10f\n" % tuple(v))
        for f in faces:
            fh.write("f %d %d %d\n" % (f[0] + 1, f[1] + 1, f[2] + 1))
