"""Do newton's ray-primitive routines return points on their own surfaces?

Every routine below is transcribed from newton `newton/_src/geometry/raycast.py`
at main. Two referees, both independent of the algorithm under test:

    residual   |F(hit point)| for the routine's own implicit surface. An
               intersection that returns a point off the surface is wrong, no
               matter how it was computed.
    reference  dense sampling of F along the ray, first sign change, bisection.

The residual test is the one that generalises: it needs no golden value, only the
surface equation, so it can be applied to every primitive in the file.
"""

from __future__ import annotations

import numpy as np

MINVAL = 1e-15
EPSILON = 1e-6
rng = np.random.default_rng(1)


# ------------------------------------------------------------------ newton code

def n_cone(o, d, radius, hh, patch=0):
    t_hit = -1.0
    if abs(hh) < MINVAL or radius <= 0.0:
        return t_hit, np.zeros(3)
    pa = np.array([0.0, 0.0, hh])
    pb = np.array([0.0, 0.0, -hh])
    ra, rb = 0.0, radius
    ba = pb - pa
    oa = o - pa
    ob = o - pb
    m0 = ba @ ba
    m1 = oa @ ba
    m2 = d @ ba
    m3 = d @ oa
    m5 = oa @ oa
    m9 = ob @ ba
    if m1 < 0.0:
        temp = oa * m2 - d * m1
        if temp @ temp < (ra * ra * m2 * m2) and abs(m2) > MINVAL:
            t_hit = -m1 / m2
    elif patch == 1 and m9 > 0.0:
        if abs(m2) > MINVAL:
            t = -m9 / m2
            tob = ob + d * t
            if tob @ tob < (rb * rb):
                t_hit = t
    if patch and t_hit < 0.0 and m9 > 0.0 and abs(m2) > MINVAL:
        t = -m9 / m2
        tob = ob + d * t
        if tob @ tob < (rb * rb):
            t_hit = t
    if t_hit < 0.0:
        rr = ra - rb
        hy = m0 + rr * rr
        k2 = m0 * m0 - m2 * m2 * hy
        k1 = m0 * m0 * m3 - m1 * m2 * hy + m0 * ra * (rr * m2 * 1.0)
        k0 = m0 * m0 * m5 - m1 * m1 * hy + m0 * ra * (rr * m1 * 2.0 - m0 * ra)
        h = k1 * k1 - k2 * k0
        if h >= 0.0 and abs(k2) >= MINVAL:
            t = (-k1 - np.sqrt(h)) / k2
            y = m1 + t * m2
            if 0.0 <= y <= m0:
                t_hit = t
    normal = np.zeros(3)
    if t_hit >= 0.0:
        hit = o + t_hit * d
        if abs(hit[2] - hh) <= EPSILON:
            nl = np.array([0.0, 0.0, 1.0])
        elif abs(hit[2] + hh) <= EPSILON:
            nl = np.array([0.0, 0.0, -1.0])
        else:
            rad = np.hypot(hit[0], hit[1])
            if rad <= EPSILON:
                nl = np.array([0.0, 0.0, 1.0])
            else:
                slope = radius / max(2.0 * abs(hh), EPSILON)
                nl = np.array([hit[0], hit[1], slope * rad])
        normal = nl / np.linalg.norm(nl)
    return t_hit, normal


def n_cylinder(o, d, r, h, barrel=0.0):
    t_hit = -1.0
    min_t = 1.0e10
    axial_scale = 0.0
    eq = r
    if barrel > 0.0 and h > MINVAL:
        eq = r + barrel - np.sqrt(barrel * barrel - h * h)
        axial_scale = (eq * eq - r * r) / (h * h)
    a_side = d[0] * d[0] + d[1] * d[1] + axial_scale * d[2] * d[2]
    if a_side > MINVAL:
        b_side = 2.0 * (o[0] * d[0] + o[1] * d[1] + axial_scale * o[2] * d[2])
        c_side = o[0] ** 2 + o[1] ** 2 + axial_scale * o[2] ** 2 - eq * eq
        delta = b_side * b_side - 4.0 * a_side * c_side
        if delta >= 0.0:
            sd = np.sqrt(delta)
            t_side = (-b_side - sd) / (2.0 * a_side)
            z_side = o[2] + t_side * d[2]
            if t_side < 0.0 or abs(z_side) > h:
                t_side = (-b_side + sd) / (2.0 * a_side)
                z_side = o[2] + t_side * d[2]
            if t_side >= 0.0 and abs(z_side) <= h:
                min_t = t_side
    if barrel > 0.0 and min_t < 1.0e10:
        hit = o + min_t * d
        radial = np.hypot(hit[0], hit[1])
        csq = barrel * barrel - hit[2] * hit[2]
        if radial > MINVAL and csq > MINVAL:
            circ = np.sqrt(csq)
            end_off = np.sqrt(barrel * barrel - h * h)
            res = radial - r - circ + end_off
            dr = (hit[0] * d[0] + hit[1] * d[1]) / radial
            da = hit[2] * d[2] / circ
            deriv = dr + da
            if abs(deriv) > MINVAL:
                rt = min_t - res / deriv
                rz = o[2] + rt * d[2]
                if rt >= 0.0 and abs(rz) <= h:
                    min_t = rt
    if abs(d[2]) > MINVAL:
        for sign in (1.0, -1.0):
            tt = (sign * h - o[2]) / d[2]
            if tt >= 0.0:
                x = o[0] + tt * d[0]
                y = o[1] + tt * d[1]
                if x * x + y * y <= r * r:
                    min_t = min(min_t, tt)
    if min_t < 1.0e9:
        t_hit = min_t
    normal = np.zeros(3)
    if t_hit >= 0.0:
        hit = o + t_hit * d
        zc = min(h, max(-h, hit[2]))
        if zc >= (h - EPSILON) or zc <= (-h + EPSILON):
            nl = np.array([0.0, 0.0, zc])
        elif barrel > 0.0:
            rl = np.hypot(hit[0], hit[1])
            ch = np.sqrt(max(barrel * barrel - hit[2] ** 2, 0.0))
            nl = np.array([hit[0] / rl, hit[1] / rl, hit[2] / ch])
        else:
            nl = np.array([hit[0], hit[1], axial_scale * hit[2]])
        n = np.linalg.norm(nl)
        normal = nl / n if n > 0 else nl
    return t_hit, normal


def n_ellipsoid(o, d, axes):
    if d @ d < MINVAL or np.any(axes < MINVAL):
        return -1.0, np.zeros(3)
    ocn = o / axes
    rdn = d / axes
    a = rdn @ rdn
    b = ocn @ rdn
    c = ocn @ ocn
    h = b * b - a * (c - 1.0)
    if h < 0.0:
        return -1.0, np.zeros(3)
    h = np.sqrt(h)
    t1 = (-b - h) / a
    t2 = (-b + h) / a
    t = t1 if t1 >= 0.0 else (t2 if t2 >= 0.0 else -1.0)
    normal = np.zeros(3)
    if t >= 0.0:
        hit = o + t * d
        inv = 1.0 / axes
        normal = hit * inv * inv
        normal = normal / np.linalg.norm(normal)
    return t, normal


def n_box(o, d, size):
    t_near, t_far = -1.0e10, 1.0e10
    near_axis = far_axis = 0
    hit = 1
    for i in range(3):
        if abs(d[i]) < MINVAL:
            if o[i] < -size[i] or o[i] > size[i]:
                hit = 0
        else:
            inv = 1.0 / d[i]
            t1 = (-size[i] - o[i]) * inv
            t2 = (size[i] - o[i]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_near:
                t_near, near_axis = t1, i
            if t2 < t_far:
                t_far, far_axis = t2, i
    normal = np.zeros(3)
    t_hit = -1.0
    if hit == 1 and t_near <= t_far and t_far >= 0.0:
        if t_near >= 0.0:
            t_hit = t_near
            normal[near_axis] = -np.sign(d[near_axis])
        else:
            t_hit = t_far
            normal[far_axis] = np.sign(d[far_axis])
    return t_hit, normal


# ------------------------------------------------------------------ surfaces

def F_cone(p, radius, hh):
    """Truncated cone: the lateral surface AND the base plane. Testing against the
    infinite cone instead reports hits below the base that the solid does not have."""
    lat = np.hypot(p[..., 0], p[..., 1]) - radius * (hh - p[..., 2]) / (2 * hh)
    return np.maximum(lat, np.abs(p[..., 2]) - hh)


def F_cyl(p, r, h):
    return np.maximum(np.hypot(p[..., 0], p[..., 1]) - r, np.abs(p[..., 2]) - h)


def F_barrel(p, r, h, br):
    side = (np.hypot(p[..., 0], p[..., 1]) - r
            - np.sqrt(np.maximum(br * br - p[..., 2] ** 2, 0.0))
            + np.sqrt(br * br - h * h))
    return np.maximum(side, np.abs(p[..., 2]) - h)


def F_ell(p, axes):
    return (p[..., 0] / axes[0]) ** 2 + (p[..., 1] / axes[1]) ** 2 + (p[..., 2] / axes[2]) ** 2 - 1.0


def F_box(p, size):
    return np.max(np.abs(p) - size, axis=-1)


def reference(o, d, F, t_max=50.0, n=200_000):
    """First entry point by dense sampling + bisection. -1 if no sign change."""
    ts = np.linspace(0.0, t_max, n)
    pts = o + ts[:, None] * d
    vals = F(pts)
    inside = vals <= 0.0
    if inside[0]:
        idx = np.argmax(~inside)
        if not (~inside)[idx]:
            return t_max
        lo, hi = ts[idx - 1], ts[idx]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if F(o + mid * d) <= 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    idx = np.argmax(inside)
    if not inside[idx]:
        return -1.0
    lo, hi = ts[idx - 1], ts[idx]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if F(o + mid * d) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def random_ray(scale=3.0):
    o = rng.normal(size=3)
    o = o / np.linalg.norm(o) * rng.uniform(0.2, scale)
    d = rng.normal(size=3)
    d = d / np.linalg.norm(d)
    return o, d


def report(name, fn, F, param, trials=4000, t_max=50.0):
    bad_t = bad_res = 0
    worst_t = worst_res = 0.0
    for _ in range(trials):
        o, d = random_ray()
        t, n = fn(o, d, *param)
        tr = reference(o, d, F, t_max)
        if (t >= 0.0) != (tr >= 0.0):
            bad_t += 1
            continue
        if t < 0.0:
            continue
        err = abs(t - tr)
        worst_t = max(worst_t, err)
        if err > 1e-6:
            bad_t += 1
        res = abs(float(F(o + t * d)))
        scale = max(1.0, np.linalg.norm(o + t * d))
        worst_res = max(worst_res, res / scale)
        if res / scale > 1e-6:
            bad_res += 1
    print(f"| {name} | {trials} | {bad_t} | {worst_t:.2e} | {bad_res} | {worst_res:.2e} |")


def main():
    print("| primitive | rays | t disagreements | worst |t - t_ref| | "
          "off-surface hits | worst residual |")
    print("|---|---|---|---|---|---|")
    report("cone r=.5 hh=.5", n_cone, lambda p: F_cone(p, 0.5, 0.5), (0.5, 0.5))
    report("cylinder r=.5 h=.5", n_cylinder, lambda p: F_cyl(p, 0.5, 0.5), (0.5, 0.5))
    report("barrel r=.4 h=.4 br=1", n_cylinder,
           lambda p: F_barrel(p, 0.4, 0.4, 1.0), (0.4, 0.4, 1.0))
    report("ellipsoid .3/.5/.7", n_ellipsoid, lambda p: F_ell(p, np.array([0.3, 0.5, 0.7])),
           (np.array([0.3, 0.5, 0.7]),))
    report("box .5/.4/.3", n_box, lambda p: F_box(p, np.array([0.5, 0.4, 0.3])),
           (np.array([0.5, 0.4, 0.3]),))


if __name__ == "__main__":
    main()
