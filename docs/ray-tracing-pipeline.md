# The ray-tracing pipeline, and the half of it this project was missing

A renderer asks one question about a ray: **what did it hit?** A fold detector asks
the dual question: **how many rays hit the same thing, and are they on the same
sheet?** The first is a search for a surface. The second is a search for a
*coincidence between rays*, which is why it needs a different data structure and a
different sampling strategy.

This note reads the four pieces of modern GPU ray tracing - the OptiX pipeline,
RTX Mega Geometry's acceleration structures, ReSTIR's resampling, and neural
denoising - and states, for each, what it means here, what was built, what was
measured, and what was refused. Numbers come from `results/lab-04-fold-index.md`;
the code is `src/limence/foldtree.py` and `src/limence/sheets.py`.

---

## 1. The pipeline: eight program types, and which of them exist here

OptiX exposes a fixed set of programmable stages. A ray is launched, walks a
traversal stack, and every hit dispatches a shader chosen by the Shader Binding
Table. The table below maps each stage onto this repository. "Same" means the
structure is identical; "N-A" means the question does not exist in this geometry.

| OptiX program | what it does | here | status |
|---|---|---|---|
| **ray generation** | launches rays, owns the payload | `foldtree.build` / the samplers in `sampling`: chooses *which* `b` to trace next | new |
| **intersection** | ray vs primitive, reports `t` | `geodesic._step`: one RK4 step is the primitive; `t` is the affine parameter | same |
| **any-hit** | may terminate early | the capture test `r < 2`: fate is decided, no more work | same |
| **closest-hit** | keeps the nearest hit | the *first* sign change of `det J` along the ray: the fold we report | same |
| **miss** | no hit | escape: `r > D` and outgoing | same |
| **exception** | error handling | `TRUNCATED`: the affine budget ran out | same |
| **direct/indirect callable** | a shader calls a shader | `foldtree.query` calling `trace` on the midpoints it chooses | same |
| **SBT** | `(ray type, instance, geometry) -> program` | the per-ray record `(b, u, detJ, sign, sheet, bracket)`; dispatch on sign | new |

Two of the eight are genuinely new work, and both are about *deciding what to do
next* rather than computing a hit: ray generation (which rays to launch) and the
SBT (what a ray's state means). Everything else already existed, because a
geodesic integrator is an intersection program with a very expensive primitive.

The mapping is not decoration. The pipeline framing is what makes the failure mode
visible: **a renderer's cost is dominated by the rays it launches and the
traversal it skips**, and this project had spent all of its effort on the
intersection program (four kernels, three orders of magnitude) and none on ray
generation. Lab 04 is the first measurement of ray generation.

## 2. Traversal is a tree search, in both directions

A BVH traversal tests a ray against a box, and if the box misses, the whole subtree
is skipped. The dual structure tests an *interval of screen angles* against an
interval enclosure of `det J`, and if zero is not in the enclosure, no fold can be
inside and the interval is skipped.

The object that plays the role of the box:

```
    node  =  [u_lo, u_hi]                  a span of log-impact-parameter
             min det J, max det J          the enclosure, from the samples under it
```

`foldtree.build(n=64)` traces 65 rays and derives the enclosures level by level;
`foldtree.sweep` reports what the traversal skips:

| level | nodes | pruned | why |
|---|---:|---:|---|
| 6 (root) | 1 | 0 | everything is under it |
| 5 | 2 | 0 | both halves contain a fold |
| 4 | 4 | 1 | |
| 3 | 8 | 5 | |
| 2 | 16 | 13 | |
| 1 | 32 | 29 | |
| 0 (leaves) | 64 | **61 (95 %)** | 3 leaves straddle a fold |

95 % of the leaves are skipped, and the surviving three are then bisected:
`query(tol=1e-4)` spends 18 more rays and returns all three folds to `|du| < 1e-4`.
Total: 83 rays for an answer that a uniform screen grid needs 10^8 rays to reach
(section 5).

**What does not transfer.** In a renderer, the traversal is 3-D and the pruning is
worth a factor of hundreds. Here the screen is axisymmetric, so the fold set is a
set of rings and the index is one-dimensional: a segment tree. The 2-D version
arrives with Kerr, where the fold set becomes a curve in the `(θx, θy)` plane and
the enclosure has to be a box in two parameters. The code is written so that only
`_levels` and `query` would change.

## 3. The Shader Binding Table is a record layout

The SBT exists so that a hit can find the code and the data for *this* ray without
a branch per ray. Here the equivalent decision is: what does a ray's state mean for
the next step? Three facts about one ray - the sign of `det J`, the sheet index,
and whether the bracket it sits in is resolved - determine whether the traversal
refines it, accepts it, or drops it.

That is why `sheet` is part of the payload and not a derived statistic. A ray
landing in a texel says nothing on its own; two rays landing in the same texel say
something, and *which sheet they are on* decides whether the pair is a defect
(resolution lost) or a feature (a second image). Section 6 measures what happens
when that label is missing.

## 4. Acceleration structures: build, refit, instance

RTX Mega Geometry's argument is that for dynamic scenes the BVH build, not the
traversal, is the bottleneck, and that its answer is to build once and reference
many times: clusters (CLAS) are built once and instanced by several BLASes, and
multi-indirect build functions let the GPU drive construction. Applied here, the
lifecycle is:

| operation | rays | cost | note |
|---|---:|---:|---|
| `build(n=64)` | 65 | 0.4 s | traces the grid, derives enclosures |
| `refit` | 65 | 0.4 s | **same cost as build** |
| `instance(m=2)` | **0** | 0.02 ms | no rays at all |
| `query(tol=1e-4)` | 18 | 12 s | bisection, lockstep over brackets |

**Refit is not cheaper than rebuild in one dimension, and pretending otherwise
would be the dishonest version of the Mega Geometry story.** The reason a renderer's
refit is cheap is that the primitives did not move, so no intersection work is
repeated; here every leaf *is* a ray, and re-deriving the enclosure means re-tracing
it. What a refit does buy is comparability: the same grid, the same brackets, so two
answers can be differenced.

**Instancing does transfer, and it transfers exactly.** Under

```
    x -> m x,      lambda -> m lambda
```

the geodesic equation is unchanged: `h = |x x v|` scales as `m`, the force
`-3 m h^2 x / r^5` scales as `m^-1`, and the acceleration `d^2x/dlambda^2` scales as
`m^-1` - so the trajectory is the *same curve* in units of `m`. `det J` is a ratio
of angles and does not depend on `m` at all. Therefore

```
    det J(b; m)  =  det J(b/m; 1)          exactly, with dt and D scaled by m
```

and an index built at `m = 1` answers for every mass with zero rays. Measured:
**bit-identical** with `dt` and `D` scaled, `3.9e+00` relative error without
(the integrator, not the geometry, is what breaks when you forget to scale).

The camera distance is *not* a scale symmetry, and the measurement says so: the
fold **count** is 3 at `D = 120`, `800` and `3200`, but the positions move by up to
`0.6` in `u`. So the index can be instanced across mass and must be rebuilt across
camera distance. This is the same distinction a renderer draws between instancing a
cluster (valid: rigid transform) and instancing it after a topology change
(invalid).

## 5. ReSTIR: the naive estimator is terrible, and by how much

ReSTIR's lesson is that shooting samples uniformly and averaging is the wrong
estimator when the integrand is concentrated, and that the fix is to sample where
the integrand is large and to reuse samples across pixels. The fold detector has
exactly the same problem, with a sharper number.

The fold is where `det J = 0`. Measured positions for `D = 800`, in
`u = log(b/b_c - 1)`:

| fold | u | b | gap to next |
|---:|---:|---:|---:|
| 0 | -13.049 | 5.19615257 | 3.214 |
| 1 | -9.834 | 5.19638360 | 3.148 |
| 2 | -6.686 | 5.20302476 | 3.204 |
| 3 | -3.483 | 5.35581780 | - |

The gaps are **constant** (`3.19 +/- 0.03`) to within the integrator's error. That
constancy is the whole story: the fold density per unit `b` is

```
    dn/db  =  1 / (3.19 (b - b_c))
```

which diverges at the critical curve. Sampling the screen uniformly in `b` is
therefore not merely suboptimal, it is *exponentially* wrong: to place a sample
at the level-crossing the quadrature solves for,

| strategy | rays |
|---|---:|
| uniform in `b` | **408 659 426** |
| uniform in `log(b/b_c - 1)` | 13 046 |
| the fold index (build + bisect) | **41** |

and the measured versions of the same comparison, at equal budgets:

| strategy | rays | folds bracketed | widest bracket (u) | median distance to a fold (u) |
|---|---:|---:|---:|---:|
| uniform in `b` | 64 | 1 | 8.90 | 3.84 |
| uniform in `b` | 1024 | 1 | 0.087 | 3.84 |
| uniform in `b` | 4096 | 3 | 0.689 | 3.84 |
| uniform in `u` | 64 | **3** | **0.21** | **1.09** |
| uniform in `u` | 4096 | 3 | **0.003** | 1.09 |
| importance `p ~ 1/abs(det J)^0.5` | 4352 | 3 | 0.010 | 3.87 |
| importance `p ~ 1/abs(det J)` | 4352 | 3 | 0.051 | 4.29 |
| fold index, `n = 16` | 47 | 3 | 8e-4 | 4e-4 |

Three readings, and the second and third are the interesting ones.

**The bracket count is the wrong metric; the bracket width is the right one.** At
4096 rays uniform in `b` "finds" all three folds - in brackets 7.3 wide in `u`, each
of which contains folds the grid cannot see. A bracket is a claim that a fold is
inside; its width is the resolution of that claim. This is why `query` reports
`width` and not just a count.

**Importance sampling of the magnitude points the wrong way here.**
`p ~ 1/|detJ|` is the principled density - it is the magnification, so it is
"sample where the image is bright" - and it is singular exactly at the folds. It
still loses to uniform in `u` on both metrics that matter (median distance to a
fold 4.29 against 1.09; bracket width 0.051 against 0.003 at a comparable budget).
The reason is measure: `|detJ|` is *smallest* in the far field and *largest* near
the critical curve, so `1/|detJ|` puts its mass where the image is dim, and a
density that diverges on a measure-zero set carries no mass at the fold itself.

That is the sharpest form of the ReSTIR lesson this problem can teach: resampling
finds structure that lives on a *region*, and the fold set is a set of points.
Uniform in `u` wins because `u` is the analytic coordinate in which the fold
density is constant - ReSTIR exists because a renderer has no closed form for its
integrand, and here the closed form is the whole point.

**Sample reuse is where the real saving is.** `query` reuses the tree's brackets:
the coarse pass says *where* to look and the bisection only refines those places.
That is ReSTIR's reservoir in the only form this problem needs - a candidate list
carried forward - and it is what turns 10^8 into 41.

## 6. Neural denoising: what would there be to denoise?

DLSS ray reconstruction and neural radiance caches exist because a path-traced
frame is *stochastic*: the estimator has variance, and a learned prior trained on
the relationship between low-sample and high-sample renders can remove it. Applied
here, the question has an awkward answer:

**`det J` has no noise.** It is not estimated; it is the solution of the variational
equations along the ray, deterministic to the last bit. There is no low-sample
render to denoise, so a denoiser would have nothing to regress.

The nearest real question is different: *given a sparse set of exact `det J`
values, predict the fold structure in between.* That is interpolation/extrapolation,
not denoising, and its answer here is already known analytically - the fold
positions are equally spaced in `u`, which is why `u` is the coordinate the index
samples in. A learned model could only recover that prior, and this repository
already has it in closed form.

So this is recorded as a research direction with a stated precondition, not a
feature:

| where learning would pay | why it does not pay here |
|---|---|
| Kerr: two-parameter fold curves, no closed form for the caustic | Schwarzschild: one parameter, spacing constant to 1 % |
| Monte Carlo estimators with variance | `det J` is exact |
| scenes with occlusion and discontinuities | the screen is smooth except at the fold |

The honest experiment that would settle it is the Kerr version: build the 2-D fold
index, then ask whether a model trained on one spin can predict the caustic
structure at another. That is a paper, not a lab.

## 7. What was measured, and what was not

| claim | number | where |
|---|---|---|
| a uniform screen grid is exponentially wasteful | 4.1e8 vs 41 rays | lab 04, table 2 |
| the fold index prunes | 61 of 64 leaves | lab 04, table 3 |
| mass instancing is exact | bit-identical, zero rays | lab 04, table 3 |
| refit is *not* cheaper than rebuild in 1-D | 0.4 s vs 0.4 s | lab 04, table 3 |
| folds are evenly spaced in `u` | 3.19 +/- 0.03 | lab 04, table 1 |
| the deepest fold needs `dt <= 0.125` | 3 folds at `dt=0.5`, 4 at `dt<=0.25` | lab 04, table 1 |
| the audit's collisions are cross-sheet | **0 of 59** | lab 04, table 4 |

The last line is a correction to this repository's own README, and it is the reason
`src/limence/sheets.py` exists. The README claimed that the photons the lens doubles up
are on different sheets, "which is a feature". The audit cannot support that claim:
with 160 rays uniform in `b`, every collision it finds - 58 adjacent and 1 far, at a
4e-3 texel - is on the **same** sheet. Those collisions are lost resolution, not
multiple images. The multiple images are real, but they live in the annulus above
`b_c` where 160 uniform rays never go.

## 8. Refused

* **A 2-D BVH.** The screen is axisymmetric; a 2-D structure would be a data
  structure with nothing to index. Kerr is the place to build it.
* **A certified enclosure.** The interval per node is `[min, max]` of the samples
  under it, which bounds `det J` *at the samples* and not between them. Calling that
  a certificate would be a lie. What is certified is a bracket (`f(lo) f(hi) < 0` =>
  a zero exists, by IVT) and the sampling guarantee (`2 delta` separation). The lab
  measures completeness against a dense reference instead of asserting it.
* **A denoiser.** Section 6.
* **A GPU kernel.** The measured cost is 6400 steps times a few hundred numpy
  operations; the interesting change is the number of rays, not the speed of one.
  `lab/lab02` already established where a compiled kernel stops paying.
