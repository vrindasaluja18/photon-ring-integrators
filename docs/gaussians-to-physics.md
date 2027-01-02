# Can a Gaussian scene become something a physics engine can use?

**Short answer: yes, but not by extracting a mesh.** The useful conversion is a
four-stage pipeline, and the stages that decide whether the physics is right are
not the ones a renderer optimises. Everything below is measured in MuJoCo 4.2 on
this machine; the numbers are reproduced by `scripts/physics_study.py` and saved
in [`results/physics.md`](../results/physics.md).

## 1. What a Gaussian scene is not

A 3DGS reconstruction gives you, per primitive: a mean `mu`, a covariance `Sigma`,
an opacity `alpha`, a colour. That is a **radiance** description. It has no inside,
no mass, no centre of mass, no inertia, no friction, no watertightness, and no
notion of which side is solid. A physics engine can consume none of it.

The engine wants something else:

| engine needs | Gaussian scene has |
|---|---|
| closed, orientable, convex-collidable geometry | a set of fuzzy ellipsoids |
| mass, centre of mass, inertia tensor | nothing (density is a choice) |
| friction, restitution, contact parameters | nothing (appearance is not dynamics) |
| a topological class (does it have a hole?) | nothing (only how it looks) |

## 2. The pipeline that works

```
   Gaussian scene
     -> density field  rho(x) = sum_i alpha_i exp(-1/2 (x-mu_i)^T Sigma_i^-1 (x-mu_i))
     -> iso-surface at rho = c                    (the one free parameter: c)
     -> watertight mesh
     -> convex decomposition (V-HACD or primitives)
     -> exact mass properties per part            (signed tetrahedra, this repo)
     -> MJCF/URDF with <inertial> + geoms + contact parameters
```

`src/limence/shape.py` implements the last three stages exactly: `polyhedron_properties`
integrates volume, centre of mass and inertia over a closed polyhedron, validated
against the analytic cube (`m a^2 / 6`), the 1x2x3 box, and the cylinder.

## 3. What the conversion costs, measured

### 3.1 Statics does not care (and that is a trap)

Dropped onto a plane, from 1 m, 4 s of MuJoCo:

| object | analytic | convex hull | OBB | truth |
|---|---|---|---|---|
| cube | 0.4999 | 0.4999 | 0.4999 | 0.5 |
| cylinder | 0.4999 | 0.4999 | 0.4999 | 0.5 |

Every representation rests at the same height. **A settle test will tell you the
conversion is fine when it is not.** This is the single most misleading check in
the pipeline.

### 3.2 Inertia is where the representation leaks into the dynamics

Same objects, same density, mass properties computed exactly from each
representation:

| object | rep | volume | I1 | I2 | I3 |
|---|---|---|---|---|---|
| cube | analytic / hull / OBB | 1.0000 | 0.1667 | 0.1667 | 0.1667 |
| cylinder | analytic / hull | 0.7832 | 0.0976 | 0.1141 | 0.1141 |
| cylinder | OBB | 0.9957 | 0.1652 | 0.1656 | 0.1656 |
| torus | analytic | 0.7297 | 0.1591 | 0.1591 | 0.2957 |
| torus | convex hull | 0.9929 | 0.1780 | 0.1780 | 0.3197 |
| torus | OBB | 1.4450 | 0.3781 | 0.3781 | 0.6960 |

Read the ratios, not the absolute numbers:

* a **box proxy** for a cylinder is 1.7x too heavy and 1.7x too hard to spin;
* a **box proxy** for a torus is 2.0x too heavy and 2.4x too hard to spin;
* a **convex hull** of a torus is 36% too heavy and 8% too hard to spin, and it
  costs you the hole.

Torque response, tumbling, and anything that couples rotation to contact will be
wrong by those factors, and it will look *plausible*. That is the dangerous case.

### 3.3 Topology is not a metric, it is a yes/no

Drop a 0.14 m ball through the 0.35 m hole of a torus (`R = 0.6`, `r = 0.25`):

| representation | ball ends at | verdict |
|---|---|---|
| single convex hull (what a mesh geom is in MuJoCo) | z = 0.640 | **rests on top** |
| 14 capsules around the centreline (convex decomposition) | z = 0.140 | **passes through** |

No amount of mesh resolution fixes this. MuJoCo treats a mesh geom as its convex
hull, so a perfectly reconstructed, perfectly watertight torus with 1152 triangles
is a **solid puck** to the engine. The fix is decomposition, and decomposition is
a decision about which contacts exist, not about fidelity.

### 3.4 Scale is the parameter nobody reports

The iso-level `c` (equivalently the number of standard deviations at which a splat
is "solid") is the only handle the reconstruction has on physical size. A splat cut
at 1 sigma versus 3 sigma differs by **27x in volume**, so mass, inertia and
gravity response scale with a number that is normally set by eye.

The calibration that works is not visual: pick `c` so that one measurable quantity
matches — total mass on a scale, or the settling time of a known drop. A
reconstruction with no scale calibration is a physical object of unknown mass, and
simulators will happily simulate it.

## 4. So what is the "better physical representation"?

Not more triangles. Ranked by how much they change the simulated outcome:

1. **convex decomposition** — decides which contacts exist at all (hole vs puck);
2. **exact mass properties** — decides how the object responds to torque, off by
   up to 2.4x for box proxies;
3. **scale calibration** — decides mass, off by up to 27x if the iso-level is
   arbitrary;
4. **the visual mesh** — decides nothing in physics.

That is the inversion worth remembering: the representation a renderer is proudest
of (a dense, watertight, photoreal mesh) sits at the bottom of the list, and the
one it never produces (a convex decomposition with exact inertia) sits at the top.

## 5. What this does not solve

* **Contact parameters.** Friction and restitution are not recoverable from
  appearance. They need system identification from video (drop, slide, topple),
  and that is a separate inverse problem.
* **Deformables.** Everything here is rigid. A Gaussian scene of a cloth or a
  cable needs a different target representation entirely (particle + constraint
  graph), and the mass-spring parameters are again not visible.
* **Articulation.** A scene with a drawer or a hinge needs a kinematic tree, which
  is a *segmentation* problem before it is a geometry problem.
* **Uncertainty.** The iso-level uncertainty should propagate into a mass
  uncertainty, and it currently does not. Interval arithmetic over the mass
  integral would give bounds; that is not implemented.

## 6. Reproduce

```bash
pip install mujoco
PYTHONPATH=src python scripts/physics_study.py     # the tables above
python -m pytest -q tests/test_shape.py            # the exact-mass-property pins
```
