# Contribution plan for newton-physics/newton

Three levels, in the order they should be opened. Every number below was measured
here; the harness that measures them is `scripts/audit_newton_math.py`.

Context that shapes all of it: newton merged **84 of its last 100 closed PRs**, 41
of them from outside contributors. The bar is not "is it clever", it is "is it a
real defect, is it demonstrated, is it small".

---

## Level 1 - a maths bug: an integral that does not check its own hypotheses

`newton/_src/geometry/inertia.py::compute_inertia_mesh` computes volume, centre of
mass and inertia of a triangle mesh by the divergence theorem:

```
    V = (1/6) sum_triangles  a . (b x c)
```

**That identity requires two hypotheses**: the surface is *closed*, and it is
*consistently oriented*. The code checks neither. It computes the total, and if
the total is negative it flips the sign of everything:

```python
if V_tot < 0:                # correct only for a *uniformly* inverted mesh
    V_tot, F_tot, S_tot = -V_tot, -F_tot, -S_tot
```

For a mesh with mixed winding - which is what USD and OBJ files actually contain -
this returns a number that is wrong, with no warning. Measured on a 1152-triangle
torus (`scripts/audit_newton_math.py`, `winding_experiment`):

| triangles flipped | volume | inertia error | warning |
|---|---|---|---|
| 0 % | 0.729706 | 0 | none |
| 0.1 % | 0.728594 | 9.4e-04 | none |
| 1 % | 0.716989 | **1.7e-02** | none |
| 5 % | 0.656756 | **1.0e-01** | none |
| 20 % | 0.432156 | **4.2e-01** | none |
| 50 % | 0.001747 | **1.5e+00** | none |

The same hole opens for an *open* mesh: the integral is simply not defined, and the
answer looks reasonable.

### The certificate, and why it is free

Both hypotheses collapse into one 3-vector, the **vector area**:

```
    A = (1/2) sum_triangles  (a x b + b x c + c x a)
```

`A = 0` exactly if and only if the surface is closed and consistently oriented.
It is the gradient of the volume with respect to the choice of reference point, so
it is precisely "how much the answer depends on something the answer must not
depend on". Measured:

| mesh | `|A| / total area` | volume shift under a reference move |
|---|---|---|
| closed, consistent | **1.0e-16** | 6.1e-16 |
| 0.1 % flipped | 1.3e-03 | 1.1e-03 |
| 1 % flipped | 6.3e-03 | 4.0e-03 |
| 10 triangles removed | 5.3e-03 | - |

`A` is accumulated in the same loop as `V`, so the check costs **three additions per
triangle** and no extra pass. The defect measure is dimensionless (`|A|/S`, `S` the
total area), so one threshold serves every mesh.

### Proposal

1. `compute_inertia_mesh` accumulates `A` and the total area `S` (two extra outputs
   from the existing kernel; the tiled reduction already exists).
2. If `|A| > tol * S`, emit `NewtonWarning` naming the prim and the defect size,
   and do not silently report inertia - either refuse, or fall back to the convex
   hull with a warning that says which.
3. Tests: torus with 1 % flipped triangles, open mesh, uniformly inverted mesh
   (must stay silent and correct), and a closed consistent mesh at 1e-16.

**Acceptance**: the 1 % case warns; the 0 % case is bit-identical to today.

This is the shape of the lerobot-style contribution: not a typo, but a function
whose contract is violated silently, plus the cheapest possible witness.

---

## Level 2 - a maths property turned into a benchmark

Properties that must hold for *any* input, so they can be tested without golden
numbers:

| property | statement | what it catches |
|---|---|---|
| SE(3) equivariance | `hull(R v + t) = R hull(v) + t`, `I(R v + t) = R I R^T` | tolerance bugs in `remesh_convex_hull` welding, OBB axis sign errors |
| parallel-axis consistency | `I(ref) - I(com)` is exactly `m(r^2 1 - r r^T)` | a sign slip in `transform_inertia` |
| principal-moment triangle inequality | `I1 + I2 >= I3` | already enforced by `verify_and_correct_inertia` - so *test* it, don't re-add it |
| decomposition of displacement | `material_displacement_sq` needs the **full** tensor | an isotropic shortcut is 18 % wrong (measured below) |

The last one, measured on a `0.5 x 0.2 x 0.1` box moved and rotated by 0.9 rad:

| | value | Monte Carlo | error |
|---|---|---|---|
| newton's formula | 0.12565541 | 0.12572647 | 5.7e-04 |
| same with a scalar (isotropic) inertia | 0.10295200 | 0.12572647 | **1.8e-01** |

So `material_displacement_sq` is correct **and** the obvious optimisation of it is
not. That is a benchmark with teeth: it pins the full tensor, and it would have
caught the 18 % version.

**Deliverable**: `newton/tests/test_inertia_properties.py` - property-based tests
(`hypothesis` or plain randomized) over SE(3) invariance and the radius-of-gyration
inequality, plus the displacement table as a regression benchmark. This is a test
PR, not an API change, which is why it is second.

---

## Level 3 - speed by removing recomputation, exactly

`compute_inertia_mesh` is called **once per mesh**, per prim, at model-build time
(`newton/_src/usd/_mesh_loading.py:908`). Each call does:

```python
wp.zeros(1, dtype=wp.vec3)      # 3 small allocations
wp.launch_tiled(dim=1, ...)     # one kernel launch per mesh
vol_warp.numpy(); com_warp.numpy(); I_warp.numpy()   # 3 host synchronisations
```

For a scene with N meshes that is **N launches and 3N host round-trips**, all
serialised inside a Python loop.

The mathematical reason a batched version is *exact* rather than a shortcut:

* the integral is a **sum over triangles**, and no triangle belongs to two meshes;
* therefore the sum is a **segmented reduction**, and segmented reductions are
  associative - the order of accumulation does not change the value;
* each mesh keeps its own reference point (the bounding-box centre), so the
  float64 conditioning argument in the current code is preserved, and `A` from
  level 1 rides along for free.

Proposal: `compute_inertia_meshes(density, meshes: list[(vertices, indices)])`
packing all triangles into one array with a per-mesh `mesh_id`, one launch, one
segmented reduction, one host read. Keep `compute_inertia_mesh` as a thin wrapper so
nothing downstream breaks.

Expected effect (to be measured, not claimed): N launches -> 1, 3N syncs -> 1.
On a 5,000-mesh scene that is the difference between seconds and milliseconds at
build time.

Second, smaller instance of the same idea: the convex hull is **SE(3)-equivariant**,
so a hull cache keyed by the *shape* hash is valid under any pose change. If the
cache is currently keyed by instance, re-posing a scene re-hulls it for nothing.

---

## Order of operations

1. **Issue with the winding measurement** (level 1). Attach the table. No code yet.
2. **Test PR** (level 2) once someone says the direction is wanted - tests are the
   cheapest thing to accept and they make level 1 obviously correct.
3. **Level 1 patch**, small, with the warning and the four tests.
4. **Level 3**, only after 1-3 have landed: it is the one that needs a maintainer's
   opinion on API shape.

## What not to do

* Do not propose new primitives or new shapes. They are complete and correct.
* Do not reformat, rename, or "clean up" adjacent code in the same PR.
* Do not file a feature without a measured defect or a measured cost - the
  contribution guide says exactly this, and 81 of the last 100 closed PRs did not.

## Honest note on this harness

My first transcription of `material_displacement_sq` produced a value 1.33x too
large, because I read `sqrt((tr(R)-1)/2)` as `sin(theta/2)` when it is
`cos(theta)`. The Monte Carlo referee caught it in one run. That is the whole
argument for the harness: the formulas are right, and the only way to know that
is to check them against the solid rather than against each other.
