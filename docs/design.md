# System design

How the repository is put together, why it is put together that way, and which
checks would catch which failure. Written to be read before changing anything.

## 1. What the system is for

Three questions, one codebase:

| question | entry point | output |
|---|---|---|
| which integrator should a GRRT code use? | `python -m limence.bench` | six tables in `results/` |
| what does the lens map do to an image? | `limence.tangent`, `limence.injectivity` | `det J`, fold counts, collision curves |
| where are the folds, and what does finding them cost? | `limence.foldtree`, `limence.sheets` | fold positions, ray budget, sheet labels |
| can a reconstructed scene drive a physics engine? | `limence.shape`, `scripts/physics_study.py` | mass properties, MuJoCo runs |

The unifying object is **a map and its derivative**. Everything is either a way to
compute that derivative, a way to summarise it, or a way to check that the summary
is not lying.

## 2. Architecture

```
                    ┌──────────────────────────────────────────┐
                    │  geodesic.py   (no dependencies)         │
                    │  x'' = -3M h^2 x / r^5                   │
                    │  rk4 | verlet | yoshida | DOP853 ref     │
                    └───────────────┬──────────────────────────┘
                                    │ rays
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
    ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
    │ tangent.py       │  │ injectivity.py   │  │ shape.py         │
    │ variational eqs  │  │ screen -> sky    │  │ points -> hull   │
    │ det J, folds     │  │ collisions vs    │  │ OBB, volume,     │
    │ Benettin QR      │  │ texel size       │  │ COM, inertia     │
    └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
             │                     │                     │
             └──────────┬──────────┴──────────┬──────────┘
                        ▼                     ▼
              ┌──────────────────┐  ┌──────────────────────┐
              │ bench.py         │  │ scripts/             │
              │ six tables       │  │ figures.py  (GIF/PNG)│
              │ -> results/*.md  │  │ physics_study.py     │
              └──────────────────┘  │   (MuJoCo in the loop)│
                                    └──────────────────────┘
```

**Dependency rule: arrows point one way only.** `geodesic` knows nothing about
derivatives, tables or rendering. `tangent` and `injectivity` know about rays but
not about each other. Only `bench` and `scripts/` are allowed to know about
everything, and they are the only places that print. Nothing in `src/limence` imports
`mujoco`, `PIL`, or reads/writes files - that keeps the physics importable in a
notebook and testable in milliseconds.

## 3. Interfaces

```python
# rays
integrate_rk4(b, dt, D=800.0, m=1.0)      -> dict(status, x, v, E, h, steps, ...)
integrate_reference(b, D=800.0)           -> same, DOP853 rtol=1e-12
integrate_from(x0, v0, dt, D, m)          -> same, arbitrary state (pinhole camera)

# derivative
ray_differential(b, dt)   -> dict(detJ, W, folds, trace)   # 2x2 screen->sky map
lyapunov_qr(b, dt)        -> dict(exponents, sum_log, died)

# summary of the map
audit(n, mode="linear"|"log", m=1.0)      -> dict(compression, texels, resolved_fraction,
                                                  adjacent_collisions, far_collisions)

# geometry for physics
polyhedron_properties(V, F, density=1.0)  -> dict(volume, mass, com, inertia, inertia_eig)
hull_properties(points) / obb_properties(points) -> same shape, different rep
```

Every function returns a **dict of plain numbers and arrays**. No classes, no
hidden state, no configuration objects. This is deliberate: the outputs go
straight into a table or a plot, and a dict is the least ceremony that allows that.

## 4. Invariants, and the test that holds each one

| invariant | why it matters | test |
|---|---|---|
| the batched `det J` is the scalar `det J` | one library, one answer | `test_batched_det_j_matches_the_scalar_path` |
| a reported fold is bracketed by opposite signs | IVT, not a heuristic | `test_every_bracket_is_a_certificate` |
| `det J(b; m) = det J(b/m; 1)` | instancing, with zero rays | `test_mass_instancing_is_exact` |
| a straight ray sweeps exactly `pi` | the calibration for `winding` | `test_a_straight_ray_sweeps_exactly_pi` |
| the sheet label equals the fold count outside | a label, not a guess | `test_sheet_index_agrees_with_the_fold_index` |
| `b_c = 3√3` recovered to 0.1% | the geometry is right at all | `test_shadow_edge_matches_three_root_three` |
| `det J = 1` exactly when `M = 0` | calibration of the derivative | `test_free_space_footprint_is_identity` |
| tangent map agrees with finite differences | two independent methods, not one | `test_tangent_propagation_matches_finite_differences` |
| symplectic conserves `E` at roundoff | the whole point of Part 5 | `test_symplectic_integrators_conserve_energy_to_roundoff` |
| RK4 does **not** | the contrast that makes the claim testable | `test_rk4_does_not_conserve_energy_to_roundoff` |
| cube inertia `= m a²/6`, box `1×2×3 = (2.5, 5, 6.5)` | catches axis permutations in the tensor | `test_cube_inertia_is_ma2_over_6`, `test_box_1x2x3_inertia` |
| hull volume is finite and positive | QHull triangle order is not guaranteed | `test_hull_orientation_is_fixed` |
| no lens => no collisions | the audit's ruler | `test_free_space_has_no_extra_images` |

93 tests, all closed-form or cross-method. None of them is a snapshot of a number
that "looked right".

## 5. Failure modes we have actually hit

| failure | symptom | fix | guard now |
|---|---|---|---|
| linearising `a(h)` without `δh` | `det J` off by 2.8x near the hole | add `(da/dh)δh` | cross-check vs finite differences |
| finite differences at `r≈800` | noise floor 1e-8, hides the real defect | variational equations | `ray_differential` is the default |
| inconsistent stop condition | Jacobian computed between different endpoints | propagate to a fixed `λ` | `propagate()` |
| QHull simplices inward | volume 0.003 instead of 0.78 | re-orient outward | `_outward()` + test |
| PCA bounding box on a symmetric cloud | 2x volume for a cube | min-volume box over hull normals | `test_min_volume_box_of_a_cube_is_the_cube` |
| MJCF `<geom file=...>` | schema violation | meshes live in `<asset><mesh name>` | study script |
| MuJoCo z-up vs my x-up | roll test measured height | `hypot(x, y)` | removed the test entirely |

The last one is a design decision worth stating: a test that measures the wrong
axis is worse than no test, so it was deleted rather than patched into passing.

## 6. Decisions

| decision | chosen | rejected | why |
|---|---|---|---|
| geodesic form | Cartesian `x'' = -3Mh²x/r⁵` | orbit equation `u''+u=3Mu²` | no coordinate singularity, works for 3D rays and pinhole cameras |
| derivative | variational equations | finite differences | FD has an 1e-8 floor at these distances |
| cross-check | FD, kept | trust the new method | two independent methods or nothing |
| integrators compared | RK4, Verlet, Yoshida | RK4 only | the hypothesis needs a symplectic opponent, and 2nd vs 4th order is not a fair fight |
| mass properties | exact tetrahedra | Monte Carlo sampling | exact answers make the representation error the only error |
| box proxy | min-volume over hull normals | PCA | PCA is ill-conditioned on isotropic clouds |
| figure generation | precompute paths, reveal frames | integrate per frame | cost is physics, not rendering |
| fold search | adaptive bisection in `u` | a uniform grid in `b` | measured: 41 rays against 4.1e8, `results/lab-04-fold-index.md` |
| fold enclosure | `[min, max]` of the samples, called an enclosure | a certified interval bound | the cheap one is honest if the lab measures completeness; the expensive one is not built |
| README animations | generated SVGs from library numbers | hand-drawn | a picture that can drift from the code is a bug |
| CI | workflow file prepared | none | blocked by token scope, tracked as issue #4 |

## 7. Testing strategy, four layers

1. **Closed-form pins.** Cube inertia, `4M/b` deflection, `b_c = 3√3`. If these
   fail, nothing else means anything.
2. **Cross-method agreement.** Tangent map vs finite differences; QR volume vs
   determinant. Disagreement means a bug in one of them, and the test does not say
   which - that is the point.
3. **Calibration curves.** The injectivity audit is meaningless in absolute terms;
   it becomes meaningful against the `M = 0` run of the same camera.
4. **Engine in the loop.** MuJoCo runs the same object three ways. This is the only
   layer that can catch "the representation is wrong but every metric looks fine".

## 8. Out of scope, on purpose

Kerr, deformables, contact-parameter identification, GPU kernels, and image-space
filtering. Each has an issue (#1, #5, ...) and none is half-implemented in `src/`.

## 9. Extension points

* **new integrator** - implement `fn(b, dt) -> dict(status, x, v, E, h, steps)` and
  add it to `bench.INTEGRATORS`; the tables and tests pick it up.
* **new representation** - implement `fn(points) -> dict(volume, com, inertia, ...)`
  next to `hull_properties`; the study script takes it as a string.
* **Kerr** - `geodesic.py` is the only file that knows the metric; everything
  downstream consumes rays. The fold index becomes two-dimensional: `foldtree._levels`
  and `foldtree.query` are the two functions that assume one parameter, and the
  enclosure has to become a box in `(theta_x, theta_y)`.
