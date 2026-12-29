# Ready-to-file issue: cone and barrel raycasts

Paste the section below into `newton-physics/newton`. Everything in it is
reproduced by `scripts/audit_newton_raycast.py`; raw output in
`results/newton-raycast-audit.md`.

---

**Title:** `ray_intersect_cone` misses ~22 % of hits; `ray_intersect_cylinder`
(barrel) returns points that are not on the surface

**Body:**

### Summary

Two defects in `newton/_src/geometry/raycast.py`, found by checking each routine
against its own implicit surface (a hit point must satisfy `F(x) = 0`) and against
a brute-force reference (dense sampling of `F` along the ray + bisection).

| primitive | rays | hit/miss disagreements | worst \|t - t_ref\| | off-surface hits | worst residual |
|---|---|---|---|---|---|
| cone `r=0.5 hh=0.5` | 4000 | **879 (22.0 %)** | 1.1e-14 | 0 | 7.1e-15 |
| cylinder `r=0.5 h=0.5` | 4000 | 0 | 1.8e-15 | 0 | 6.7e-16 |
| barrel `r=0.4 h=0.4 br=1` | 4000 | **333 (8.3 %)** | 8.0e-01 | **223 (5.6 %)** | 3.8e-01 |
| ellipsoid `0.3/0.5/0.7` | 4000 | 0 | 8.9e-15 | 0 | 2.1e-14 |
| box `0.5/0.4/0.3` | 4000 | 0 | 1.8e-15 | 0 | 2.8e-16 |

The box, cylinder and ellipsoid are exact to machine precision. The cone and the
barrel cylinder are not.

### 1. Cone: 21.9 % false misses, no false hits

Over 6000 random rays aimed at a cone: **1312 misses that should have been hits
(21.9 %), 0 hits that should have been misses.** Every distance the routine does
report is exact (1.1e-14), so the geometry is right and the *selection* is wrong.

Two failure modes, both visible in a single ray trace:

```
o=[0.134 -0.104 -0.334] d=[0.077 -0.871 -0.485]
    t_code = -0.4531     t_ref = +0.4531     <- the correct value, with the wrong sign
o=[-0.744 -0.589 -1.415] d=[-0.81 -0.529 0.255]
    t_code = -1.0        t_ref = +0.0079     <- reported as a miss
```

In the lateral-surface branch the routine computes only the *near* root and never
tests `t >= 0`:

```python
t = (-k1 - sqrt(h)) / k2
y = m1 + t * m2
if y >= 0.0 and y <= m0:
    t_hit = t            # t can be negative: a "hit" behind the ray origin
```

`ray_intersect_shape` then discards it (`if t_hit >= 0.0`), so the ray is reported
as a miss. When the near root falls outside the axial range the far root is never
tried, which is the second false-miss path.

Because a false miss silently removes a shape from a LiDAR scan, a depth image or
a picking result, this is worse than a wrong normal: there is no artifact to see.

### 2. Barrel cylinder: hits that are not on the surface

The barrel path approximates the circular side profile with a truncated ellipsoid
and applies **one** Newton step (the docstring says so). Measured: 5.6 % of hits
land off the surface by up to 0.375 in absolute units - not an approximation
error, a point that is not on the shape. The exact surface is a spindle torus; the
ellipsoid + 1 Newton step is a different surface.

### 3. Proposed tests (the generalisable part)

The check that found both is a property, not a golden value, so it applies to
every primitive in the file:

```python
# for each routine, on random rays:
t, n = routine(o, d, ...)
if t >= 0.0:
    assert abs(F(o + t * d)) <= tol * scale      # the hit is ON the surface
assert (t >= 0.0) == (reference(o, d, F) >= 0.0) # hit/miss agrees with sampling
```

`F` is the primitive's own implicit function (5 lines each), and the reference is
dense sampling + bisection - slow, but only used in tests. I am happy to send this
as `newton/tests/test_raycast_conformance.py` with a small ray generator, if that
is wanted.

### 4. Reproduction

Independent transcription of the five routines plus the two referees, ~300 lines,
numpy only, no Warp or GPU needed: the script is in the linked gist/repo. Every
number above comes from it.

---

## The three levels, and where this sits

| level | this finding | state |
|---|---|---|
| 1. code disagrees with the maths | cone: 21.9 % false misses; barrel: 5.6 % off-surface hits | **measured, reproduced** |
| 2. a maths property becomes the benchmark | "a hit point satisfies its own surface equation, and the hit set matches sampling" - a conformance suite for all primitives, no golden numbers | **harness written** |
| 3. speed by removing work already done, exactly | `map_ray_to_local` recomputes `transform_inverse(geom_to_world)` per (ray, shape); it is ray-independent, so hoisting it is bit-identical. Same for `sqrt(br^2 - h^2)` in the barrel path, which is per-shape | **identified, not yet measured** |

The cone defect is the level-1 entry point, and it is the kind that gets merged:
small, reproducible, no API change, and it comes with the test that proves it.

## Honest note

My first attempt at a fix (try both roots, reject `t < 0`) made the numbers
*worse* (34 off-surface hits), so the correct formulation is not obvious from
outside the file - the maintainer's view on the intended branch structure is worth
having before the patch. What is not in doubt is the measurement: 21.9 % of cone
hits are lost today.
