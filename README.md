<h1 align="center">limence</h1>

<p align="center"><b>A certificate layer for renderers that predict.</b></p>

<p align="center">
<b>Vrinda Saluja</b> &nbsp;·&nbsp; <a href="https://github.com/vrindasaluja18">@vrindasaluja18</a> &nbsp;·&nbsp; <a href="https://www.linkedin.com/in/vrinda-saluja-rl/">LinkedIn</a> &nbsp;·&nbsp; 2026
</p>

<p align="center">
<a href="#tests"><img src="https://img.shields.io/badge/tests-106%20pinned-brightgreen?style=flat-square" alt="tests"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="license"></a>
<a href="#the-two-objects"><img src="https://img.shields.io/badge/integrators-4%20compared-00aaff?style=flat-square" alt="integrators"></a>
<a href="#what-we-found"><img src="https://img.shields.io/badge/week%201%20hypothesis-falsified-orange?style=flat-square" alt="negative result"></a>
<a href="#the-trap-that-cost-a-day"><img src="https://img.shields.io/badge/trap-linearising%20a%20conserved%20constant-ff6b35?style=flat-square" alt="trap"></a>
<a href="https://github.com/teerthsharma/caustic"><img src="https://img.shields.io/badge/inherits%20from-teerthsharma%2Fcaustic-blueviolet?style=flat-square" alt="upstream"></a>
<a href="https://github.com/vrindasaluja18/limence/actions/workflows/ci.yml"><img src="https://github.com/vrindasaluja18/limence/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
<a href="#kernels"><img src="https://img.shields.io/badge/kernels-4%20backends%2C%20same%20fate-2c6f86?style=flat-square" alt="kernels"></a>
<a href="https://vrindasaluja18.github.io/limence/"><img src="https://img.shields.io/badge/project%20page-live-e0a44b?style=flat-square" alt="project page"></a>
<a href="results/lab-02-c-kernel.md"><img src="https://img.shields.io/badge/speed-1.1k%C3%97%20vs%20a%20python%20loop-b5761f?style=flat-square" alt="speed"></a>
</p>

**Named for the Latin *limen* - a threshold.** A lensed image has them: the place where one image
becomes two, the place where brightness diverges, and the place below which a fold is
*sub-liminal* - real, unobservable, and therefore not a training target. `limence` computes those
thresholds instead of learning them.

A ray tracer near a black hole computes one map: screen angle to sky angle. This repository studies
the derivative of that map, because the derivative carries a pixel's footprint forward and its
sign changes are exactly where images fold.

**Instance #1 is a Schwarzschild black hole. The claim is not about black holes** - see
[the certificate framework](docs/certificates.md) and the [grazing-surface instance](lab/lab09_two_instances.py).

Units `G = c = M = 1`: horizon `r = 2`, photon sphere `r = 3`, shadow edge `b_c = 3√3 = 5.19615`.

<p align="center">
<img src="docs/img/footprint.gif" width="860" alt="det J along one ray">
</p>

<p align="center"><sub>
One ray at <code>b = 1.15 b_c</code>. The right panel is <code>det J</code>: the area of the pixel's
footprint on the sky. It starts at 1 (no lens), collapses through zero where the ray grazes the
photon sphere, flips sign, and leaves magnified by four orders of magnitude. The colour change is
the fold: the ray crossed onto the other sheet of the image.
</sub></p>

## The claim, in four numbers

Every number below is measured in this repository, and each one has a command in `results/` that
reproduces it. None of them is an estimate.

| | result | how |
|---|---|---|
| **41** | quadratures place every count change exactly, against `4.1×10⁸` sampling the screen | [lab 04](results/lab-04-fold-index.md) — root of a monotone integral vs brute force |
| **48 ms** | bounds the image count of a strip, against `65.6 s` tracing it | [lab 06](results/lab-06-blind-folds.md) — quadrature + root vs the fold index |
| **0.87 %** | of the screen carries more than one image, and it is the ring | [lab 07](results/lab-07-certified-prediction.md) — multiplicity over a full frame |
| **2 of 5** | folds are above one pixel at `2°` and 1080 px; the rest cannot be labelled | [lab 07](results/lab-07-certified-prediction.md) — the blindness inequality |

## The five certificates

These are not properties of the scene. They are properties of the map, and they are computable
before any model exists. `docs/certificates.md` states them with no astrophysics in them;
`src/limence/certify_map.py` implements them over plain callables.

| certificate | question | here | how |
|---|---|---|---|
| count | how many pixels see the same sky direction? | `floor(turning / π)` | integer, from monotonicity |
| fold | where does that count change? | `turning(b) = nπ` | one bracketed root |
| order | how fast do branches separate? | `1.000`, `\|det J\| → 0` | fitted local exponent |
| observability | is the fold above the pixel pitch? | `2 of 5` | an inequality |
| transport | what weight does each branch carry? | `1/\|det J\|` | ray differentials |

A renderer should not be asked to learn any of these five.

### Certificates as data, for any map

The five questions are about a callable, not a scene, so they have a container:
`limence.certificate` gives one row per query point - `det J`, sheet, count, margin, status -
and an `Audit` that counts what the rows say. Two rules are enforced, not documented: a
count that could not be computed is `-1` (never `0`), and a map that is singular over an
interval reports *no count at all*, because a continuum of preimages is not a countable
ambiguity. Run `PYTHONPATH=src python lab/lab11_world_models.py`; the API page is
[`docs/certificate-api.md`](docs/certificate-api.md).

### The sheet claim, verified

The screen is not one image of the sky. A source `0.005 rad` off the optical axis is seen at
**7 distinct screen radii** inside a `b <= 60` screen — one per sheet — with the azimuth
alternating between the source's own side and the opposite one. The count grows without
bound as the screen edge approaches the critical curve: `1 -> 3 -> 5 -> 7 -> 9` as `b_lo`
goes from `b_c(1+1e-2)` to `b_c(1+1e-12)`, because the swept angle gains exactly
`ln 10` rad per decade. Measured in [`lab/lab10_sheets.py`](lab/lab10_sheets.py), written up
in [`results/lab-10-sheets.md`](results/lab-10-sheets.md).

```python
from limence import sheets

sheets.sky_angle(6.0)                      # where the ray at b = 6 lands, radians from the axis
sheets.sheet_index(6.0)                    # 0 - the primary image
b, sheet, same_side = sheets.preimages(0.005)
# 7 screen radii, sheets 6..0, azimuth alternating own / opposite
```

The lab also found two defects, which is the point of running it: `certify.turning` returned
`1e137 rad` at `b_c(1+5e-8)` (the cubic has a double root there; fixed by solving in the
offset from the photon sphere, now good to `b_c(1+1e-12)`), and the ray differential saturates
at `det J ~ -5.3e9`, so its labels reach sheet 3 where the winding reaches sheet 6. Use
`sheet_index` for depth; use `sheet_labels` only where `det J` is resolvable.

## The labs

| lab | question it settles | where |
|---|---|---|
| 01 | what does batching actually buy? | [lab-01-batching.md](results/lab-01-batching.md) |
| 02 | does the C kernel agree with numpy, and what do the flags cost? | [lab-02-c-kernel.md](results/lab-02-c-kernel.md) |
| 03 | what does the picture look like, traced in lockstep? | `lab/lab03_animate.py` |
| 04 | the fold is a thin target — how thin, and what does finding it cost? | [lab-04-fold-index.md](results/lab-04-fold-index.md) |
| 05 | which of Veach's thesis results does the sampler already rely on? | [lab-05-veach.md](results/lab-05-veach.md) |
| 06 | which folds are blind, and was the search ever needed? | [lab-06-blind-folds.md](results/lab-06-blind-folds.md) |
| 07 | the renderer predicts; what can the library certify instead? | [lab-07-certified-prediction.md](results/lab-07-certified-prediction.md) |
| 08 | the fold as a change of variables, not a detector | [lab-08-transport.md](results/lab-08-transport.md) |
| 09 | does any of this need a black hole? | `lab/lab09_two_instances.py` |

## One black hole, three ways of looking at it

<p align="center">
<img src="docs/img/space-and-light.svg" width="760" alt="A black hole drawn three ways: the embedded metric as a funnel, six null geodesics coloured by redshift, and the shadow with its photon ring seen from infinity">
</p>

<p align="center"><sub>
Space is still, light moves, and the sky is what survives. <b>Left</b>: the metric, embedded -
Flamm's paraboloid, where every circle has circumference 2&pi;r but the distance between two of them
is longer than the flat-space difference. <b>Middle</b>: six null geodesics integrated by
<code>limence.geodesic</code>, with a photon travelling each one, coloured by
<code>g = &radic;(1 &minus; 2M/r)</code> at its own position. <b>Right</b>: those rays arriving at a
camera at infinity - a shadow of angular radius <code>b<sub>c</sub> = 3&radic;3</code>, and the ring
where light wound around <code>r = 3M</code> before escaping.
</sub></p>

A photon climbing out of the well is not absorbed; it is *degraded*. The conserved quantity is
`E_inf`, and a static observer at `r` measures `E_inf / sqrt(1 - 2M/r)`, so light emitted at `r`
arrives with `g = sqrt(1 - 2M/r)` of its energy. Because `I_nu / nu^3` is invariant along the ray
(Liouville), the surface brightness falls as `g^4`, not as `g`:

| emitted at | `g` | brightness `g^4` | arrives as |
|---|---:|---:|---|
| `r -> infinity` | 1.000 | 1.000 | unchanged |
| `r = 6M`, the ISCO | 0.816 | 0.444 | 6500 K seen as 5300 K |
| `r = 3M`, the photon sphere | 0.577 | 0.111 | 3750 K - the colour of the ring |
| `r = 2.5M` | 0.447 | 0.040 | 2900 K, deep orange |
| `r -> 2M` | 0.000 | 0.000 | infinitely dimmed, never lost |

The fourth power is the whole reason an accretion flow is bright at its inner edge and black inside
it, and it is the difference between a picture that looks plausible and one that is wrong by an
order of magnitude in the middle. `src/limence/energy.py` is that table; `scripts/animation_space_light.py`
draws the plate from it and from the integrator, so neither can drift.

## Use it

```bash
pip install "limence[scipy] @ git+https://github.com/vrindasaluja18/limence"
```

Not on PyPI yet. The distribution is `limence`; the import is `limence`.

```python
import numpy as np
import limence

# one ray: the derivative of the map, and where it folds
r = limence.ray_differential(6.0, dt=0.25)
r["detJ"], r["folds"]            # (-105085.98512405707, 3)

# a bundle: 100 000 impact parameters in one call, struct-of-arrays
b = np.linspace(1.0, 20.0, 100_000)
batch = limence.integrate_many(b, dt=1.0)
batch["status"]                  # int8: 0 escaped, 1 captured, 2 truncated
                                 #       (names in limence.STATUS_NAMES)
```

Only `numpy` is required. `scipy` is needed for `integrate_reference` (DOP853), `audit`
and `shape`; those live behind the `[scipy]` extra and are imported on first use, so
`import limence` stays cheap.

**The scalar and batched kernels are the same kernel.** `integrate_many` evaluates the
same expression tree as `integrate_rk4` once per row, and `tests/test_batch.py` asserts
bitwise equality of `x`, `v` and `steps` over ten impact parameters - including
`b_c(1 +/- 1e-6)` - and three step sizes. Two traps had to be removed to make that true,
and both are worth knowing:

| trap | symptom | fix |
|---|---|---|
| `np.float64 ** 5` vs `np.power(array, 5)` | 1 ulp in ~5% of evaluations | one `_pow()` used by both paths |
| `np.linalg.norm(x)` vs `np.linalg.norm(x[None], axis=1)` | 1 ulp in ~10% | one `_norm()` used by both paths |

Each is invisible in a single call and fatal near `b_c`, where a 1-ulp difference in one
step amplifies to 1e-9 by the time the ray leaves. A `det J` that is "almost" right at the
shadow edge is the one thing this repository cannot ship.

## Kernels

One call, four implementations, and a conformance test between them:

```python
import numpy as np, limence

b = np.linspace(1.0, 20.0, 20_000)
limence.integrate_many(b, dt=1.0)                      # numpy  (always available)
limence.integrate_many(b, dt=1.0, backend="numba")     # [fast]  JIT, threads
limence.integrate_many(b, dt=1.0, backend="c")         # [c]     gcc, -O3, no build step
limence.io.save("sky.lmnb", **limence.integrate_many(b, dt=1.0))
```

| backend | needs | 5 000 rays | agrees with numpy |
|---|---|---:|---|
| python loop | — | 18 rays/s | exactly (it *is* the scalar code) |
| `numpy` | numpy | 2 511 rays/s | reference |
| `numba` | `[fast]` | 7 041 rays/s (1 thread) | steps and fates identical, `1.8e-11` in `x` |
| `c` | a C compiler | 7 254 rays/s | steps and fates identical, `2.3e-11` in `x` |
| `c` + `-ffast-math` | same | **20 197 rays/s** | `6.6e-10`, still the same step counts |

The C backend compiles `lab/c/kernel.c` into `~/.cache/limence/` the first time you
ask for it, keyed by source hash and flags. There is no build step at install time
and no compiled artefact in the wheel; if there is no compiler the backend is
simply not offered.

Nothing here is hand-vectorised, and [lab 02](results/lab-02-c-kernel.md#3-the-simd-ceiling-measured-before-writing-intrinsics)
has the measurement that decided it: rays leave the loop at different steps, so a
4-wide lockstep has a **2.74x ceiling** — below what one compiler flag already
gives.

## Files

A trace is a data type, not a printout. `.lmnb` is a 24-byte header, a field
table, aligned payload and a SHA-256 trailer; `load` returns **read-only memmap
views**, and `js/limence-io.js` reads the same bytes into `Float64Array` views (a test
shells out to node and compares them value by value).

```python
out = limence.integrate_many(b, dt=1.0)
limence.io.save("sky.lmnb", **out)          # 200k rays -> 15 MB
back = limence.io.load("sky.lmnb")          # 0.29 ms, zero copy, verified by default
```

## Lab

The kernel is measured, not asserted. `lab/lab01_batching.py` writes the CSVs and
the figures under `results/`; `results/lab-01-batching.md` is the write-up.

![a bundle traced in lockstep](docs/img/lockstep.gif)

Sixty rays in lockstep, thirty of them inside `b_c` (`lab/lab03_animate.py`). Amber falls
in, teal leaves. The right panel is the argument of both labs: the batch runs until the
**last** ray stops, and the dashed line — how many four-wide SIMD lanes are still fully
busy — is where lab 02's 2.74x ceiling comes from.

![throughput](results/figures/fig1_throughput.png)

**18 rays/s in a Python loop, 2 511 rays/s in a batch, 20 197 rays/s when a compiler
owns the inner loop.** The workload turns out to be bimodal - 800 steps if the ray
falls in, 1 600 if it leaves - with no long tail, so "balancing" a bundle by
bucketing it buys nothing: the kernel already compacts the active set. That
negative result, and the SMT caveat behind a 2.47x-on-4-threads number, are in
[results/lab-01-batching.md](results/lab-01-batching.md).

Lab 02 takes the kernel to C and asks what the flags cost: gcc's **default**
`-ffp-contract=fast` loses 20x the agreement for 1.7 % speed, `-ffast-math` is the
real 2.8x, and the SIMD ceiling was measured before any intrinsics were written.

![tradeoff](results/figures/fig5_tradeoff.png)

[results/lab-02-c-kernel.md](results/lab-02-c-kernel.md)

## What we are doing

A renderer is not in the business of drawing photons. It is in the business of composing one map

```
    screen angle  theta  ->  sky direction  beta(theta)
```

Everything an image contains is a property of that map. Brightness is its Jacobian determinant
(`det J`), magnification is `1/|det J|`, and the places where `det J -> 0` are the caustics - the
shadow edge, the Einstein ring, the corners where a lensed galaxy folds over itself.

Two different things are usually confused under the word "caustic", and this repository keeps
them apart:

| what | mathematics | `det J` | where |
|---|---|---|---|
| **crease** (fold) | the map is singular there | `-> 0`, changes sign | shadow edge, `b = b_c` |
| **sheet** (cover) | the map is many-to-one, but locally fine | finite, well conditioned | the photon ring, images `n = 0, 1, 2, ...` |

A fold detector sees the first and is blind to the second. That distinction is not ours - it is
lifted from `teerthsharma/caustic`, and it is the reason this project exists in its current shape.

<p align="center">
<img src="docs/img/folds.gif" width="860" alt="folds accumulating">
</p>

<p align="center"><sub>
Walking one ray towards the critical curve. The deflection diverges logarithmically, so the ray
winds more, and <code>det J</code> changes sign more often. The folds do not stop: they accumulate.
</sub></p>

## Why we are doing it

Three reasons, in increasing order of ambition.

1. **Correctness.** `det J` is what a renderer needs for filtering, mip selection and antialiasing.
   If it is wrong near a caustic, every pixel near the shadow edge is wrong in a way that no
   amount of supersampling fixes.
2. **Integrator choice.** Every GRRT code integrates these geodesics with a high-order Runge-Kutta.
   The system is Hamiltonian, so symplectic integrators are available and conserve phase-space
   volume exactly. Whether that matters *for images* had not been measured. We measured it. The
   answer, so far, is "not in the way the folklore claims" - see below.
3. **The inverse problem.** If the map is the object, you can *prescribe* it. Fix the magnification
   field you want, solve for the mass distribution that produces it: that is a Monge-Ampere
   problem, and it is the honest form of "manipulate the shape".

## The two objects

`src/limence/tangent.py` carries both, and they answer different questions.

```python
ray_differential(b)   # the renderer's object: 2x2 map from screen angles to sky directions
                      #   -> det J, the 2x2 matrix, and the number of sign flips (folds)

lyapunov_qr(b)        # the dynamical-systems object: the cocycle of flow Jacobians along the ray,
                      #   kept separable by Benettin QR (as in teerthsharma/caustic)
                      #   -> mean log growth rate per direction, and directions that died
```

They agree with each other and, in free space, with the identity. `det J = 1` exactly when `M = 0`,
which is the only calibration that matters.

## What we found

Full output, unedited: [`results/first-run.md`](results/first-run.md).

**1. Integrator convergence is textbook.** Deflection at `b = 6M`, against DOP853 at `rtol = 1e-12`:

| integrator | observed order |
|---|---|
| RK4 | 4.16 |
| velocity Verlet | 1.92 |
| Yoshida-4 (symplectic) | 3.87 |

**2. Symplectic integrators conserve energy at roundoff; RK4 does not.** Drift of the constants
of motion over one ray, `|dE| / |dh|`:

| b | dt | RK4 | Verlet | Yoshida-4 |
|---|---|---|---|---|
| 20 | 1.0 | 7.2e-10 / 4.7e-09 | 3.7e-15 / 8.5e-14 | 1.0e-14 / 2.8e-14 |
| 6 | 1.0 | 4.7e-05 / 1.5e-04 | 2.2e-15 / 6.4e-14 | 4.4e-15 / 6.5e-13 |
| 5.3 | 1.0 | **1.1e-03** / 2.8e-03 | **1.0e-13** / 3.9e-13 | 2.9e-13 / 2.2e-13 |

**3. And it buys nothing measurable for the image.** Shadow edge by bisection on capture, exact
value 5.19615:

| integrator | dt = 1 | dt = 0.25 |
|---|---|---|
| RK4 | 0.007 % | 0.000 % |
| Verlet | 18.6 % | 0.263 % |
| Yoshida-4 | 7.9 % | 0.009 % |

The Liouville volume of the 4x4 phase-space Jacobian is `1.000000` for both symplectic and RK4,
to the finite-difference floor. **So the week-1 hypothesis - "symplectic conserves image flux where
RK4 leaks it" - is falsified by every metric we can measure.** It is recorded here rather than
quietly dropped. What survives is narrower and more interesting: conservation and geometry are
different things, and an image depends on the second.

**4. Folds accumulate at the critical curve.** `det J` and the fold count for a ray walked towards
`b_c`:

| `b/b_c - 1` | fold crossings | steps | `det J` at the sky |
|---|---|---|---|
| 1e-2 | 4 | 6,434 | +2.03e+06 |
| 1e-3 | 5 | 6,450 | -5.14e+06 |
| 1e-4 | 5 | 6,466 | -1.39e+08 |
| 1e-5 | 6 | 6,481 | +2.04e+09 |
| 1e-6 | 6 | 6,491 | +1.05e+09 |

The number grows like `log(1/(b - b_c))`, which is exactly how the deflection diverges. There is no
last fold to find; the critical curve is an accumulation point.

**5. The lens does not lose information - it duplicates it.** Collision audit: neighbouring screen
pixels that still land in different texels of the sky, with the same camera at `M = 0` as the
calibration.

| texel (rad) | resolved, free | resolved, lensed | extra images |
|---|---|---|---|
| 4e-05 | 1.00 | 1.00 | 0 |
| 2e-04 | **0.00** | 1.00 | 0 |
| 8e-04 | 0.00 | 1.00 | 0 |
| 4e-03 | 0.00 | 0.82 | 0 |

Free space collides as soon as one texel exceeds one pixel - that is the calibration mark. The
lensed camera stays resolved past it, i.e. the lens *spreads* the image.

What this table cannot say is whether a collision is a *defect* or a second image, because that
needs the sheet index. Labelling the sheets (`limence.sheets`, which counts the folds between a ray and
the outside) settles it, and it went against this README: **every collision the audit finds is on
the same sheet** - 59 of 59 at a 4e-3 texel. So that column measures lost resolution near a fold,
not multiplicity. The multiple images are real, but they live in the annulus above `b_c` where 160
uniform rays never go; [lab 04](results/lab-04-fold-index.md) has the count and
[the pipeline note](docs/ray-tracing-pipeline.md) has the reason.

<p align="center">
<img src="docs/img/audit.png" width="760" alt="compression across the screen">
</p>

## Where the fold is, and what it costs to find

![the fold is a thin target](docs/img/fold-sampling.svg)

A renderer asks what a ray hit. This project asks the dual question - *how many rays hit the same
thing, and are they on the same sheet* - and that question turns out to be a sampling problem. The
fold is where `det J = 0`, and that only happens where `b - b_c` is exponentially small.

<p align="center">
<img src="docs/img/fold-ring.gif" width="640" alt="A camera falling toward a black hole: the shadow grows, and two pink rings mark where the image folds">
</p>

<p align="center"><sub>
Generated by <code>scripts/animation_fold_ring.py</code> from the library's own integrator, not drawn
by hand. A camera falls from <code>r<sub>0</sub> = 40</code> to <code>16</code> and climbs back out,
so the loop closes; the shadow grows, and the pink rings are where <code>sin &beta; = 0</code>, which
is where <code>det J</code> changes sign. The strip underneath is the same map the
<a href="https://vrindasaluja18.github.io/limence/">project page</a> draws - sky angle
against warped screen angle, folds marked, one fixed screen position tracked across the loop. Three of
the four folds in the table below sit within a pixel of the shadow edge and cannot be separated at this
resolution; the outer ring is the Einstein ring of a camera this close to the hole.
</sub></p>

`src/limence/foldtree.py` is the acceleration structure that answers it: a hierarchy over rays whose
"bounding box" is an interval enclosure of `det J`, pruned exactly the way a BVH prunes a subtree,
with the same lifecycle - build, refit, instance. The coordinate is the whole trick. Measured on
this screen, the folds sit at

| fold | `u = log(b/b_c - 1)` | gap to next |
|---:|---:|---:|
| 0 | -13.049 | 3.214 |
| 1 | -9.834 | 3.148 |
| 2 | -6.686 | 3.204 |
| 3 | -3.483 | - |

The gaps are constant (`3.19 +/- 0.03`), so the fold density per unit `b` grows like
`1/(b - b_c)`, and sampling the screen uniformly in `b` is not merely suboptimal, it is
exponentially wrong.

That spacing now has a derivation, and it is the reason the search can be skipped
altogether. A fold is where the photon's total turn about the hole is `n pi`, and the turn
is a one-dimensional integral, so every fold is a root of a monotone function of `b`:
[lab 06](results/lab-06-blind-folds.md) places all four with **zero rays** in 48 ms, against
113 rays and 66 s for the index. Consecutive folds differ by exactly `pi` of turning, so the
spacing in `u` is `pi / |d(turn)/du|`, and that slope tends to `-1` as `b -> b_c`: `3.145`
measured with DOP853 ([lab 05](results/lab-05-veach.md)). The `3.19` above is the fixed-step
kernel reading `2.3 %` low in that slope, which is also why the deepest fold goes missing
before it goes wrong.

And most of those folds are invisible, which is the part a renderer needs: each ring is
`e^-pi = 0.0432` the width of the one outside it, so at a 2 degree field and 1080 pixels
**two of the four folds are above one pixel** and the rest cannot be separated at all. The
fold set tells you where a structure is unnecessary, not how to traverse it - there is no
BVH to beat here, because a BVH accelerates intersection with geometry and this metric has
no geometry, only an ODE per ray.

### This is not a black hole project

The black hole is **instance #1** of a domain-independent claim: *a predictor
should only be asked for what the map does not already decide.* The map decides
five things - how many branches pass through a query, where that count changes,
how fast branches separate there, whether they are above the sampling scale, and
what the Jacobian weight is - and all five are computable before training.

[`docs/certificates.md`](docs/certificates.md) states the framework with no
astrophysics in it, and [`lab/lab09_two_instances.py`](lab/lab09_two_instances.py)
runs a second instance - a height field at a grazing angle, the structure behind
layered depth and any oblique projection - through the same functions:

| | instance #1 (black hole) | instance #2 (grazing surface) |
|---|---|---|
| count | `floor(turning/pi)` | branches of `s(x)` |
| where it changes | `turning = n pi` (periodic) | `s'(x) = 0` (turning point) |
| order, measured | 1.000 | 2.000 |
| singular limit | `|det J| -> 0` | `|det J| -> inf` |
| multi-branch share | 0.87 % | 2.95 % |

Same five questions, same code, opposite singular limit. The certificate is what
tells you which case you are in - a model cannot infer it from data, because in
both cases the data looks like a smooth image.

### What is not new, stated plainly

Most of the mathematics here is old, and pretending otherwise would be the first
sign of a bad project. The honest boundary:

| claim | prior art |
|---|---|
| the image count is an integer that changes by one | **Maslov index**: Berry, *Waves and Thom's theorem* (1976); Berry & Upstill, *Catastrophe optics* (1980) |
| subrings pile up with `e^{-π}` spacing | Johnson et al. (2020), demagnification with Lyapunov exponent `γ = π` |
| brightness is a sum over preimages with `1/\|det J\|` | metaplectic geometrical optics |
| finding the screen points that connect to a sky direction through a caustic | **specular manifold sampling**: Jakob & Marschner (2012) solve exactly this with Newton iterations on the manifold; this repository solves it with one quadrature per branch |
| the estimator, and combining strategies by variance | **multiple importance sampling**, Veach (1997) — `results/lab-05-veach.md` records which of his results the sampler already relies on |

What is ours is narrower: the fold **positions** as roots of a monotone integral
(`41` rays instead of `4.1×10⁸`), the **two-mechanism split** (a periodic target
opens one branch at a time, order 1; a turning point opens two at once, order 2),
the **blindness inequality**, and the framing - certificate, then partition, then
"do not learn it". Those four are the contribution. The rest is inheritance.


### The neural renderer predicts; this library certifies

<p align="center">
<img src="docs/img/certify.png" width="920" alt="image count over the screen, det J as a simple zero at a fold, and the fit error with and without the certified singularity">
</p>

<p align="center"><sub>
Left: how many images cross each pixel. The count is a floor of the turning integral, so it
is an integer and it steps at the folds; 99.1 % of the screen is single-valued and 0.87 % is
the ring. Middle: at a fold <code>det J</code> is a simple zero, measured exponent
<code>p = 1.000</code>, so the shape of the blow-up is known. Right: dividing brightness by
that known factor - same 400 samples, same degree 12 - and the error at the fold falls by
three orders of magnitude, for no extra rays. Generated by
<code>scripts/figure_certify.py</code>.
</sub></p>

`src/limence/certify.py` returns four things a learned field should not be asked to invent, and
each one removes work instead of predicting it:

| certificate | value | what it removes |
|---|---|---|
| image count | integer, one quadrature | any learned multiplicity |
| where images merge | root of the turning integral, 0 rays | the fold search |
| how the field blows up | `det J ~ c (u - u0)`, `p = 1` | the `1/d` the model cannot fit |
| which folds exist at all | 2 of 5 above one pixel at 2 deg / 1080 px | labels no detector could produce |

Numbers and the honest limits (including where this stops working, at Kerr) are in
[lab 07](results/lab-07-certified-prediction.md).

| to place every count change by solving `turning(b) = n pi` | one quadrature, no fold search |
|---|---:|
| uniform in `b` | **408 659 426** |
| uniform in `log(b/b_c - 1)` | 13 046 |
| the fold index (build + bisect) | **41** |

<p align="center">
<img src="docs/img/fold-traversal.svg" width="660" alt="a fold index pruning and bisecting">
</p>

Sixty-five rays build the index, **61 of the 64 leaves are pruned** because zero is not in their
enclosure, and 18 more rays bisect the three survivors to `|du| < 1e-4`. The measured version of
the same comparison, at equal budgets: 64 rays uniform in `b` produce one bracket 8.9 wide in `u`;
64 rays uniform in `u` produce three brackets 0.21 wide. A bracket is a claim that a fold is inside
it, and its width is the resolution of that claim.

Two things did not transfer from the GPU literature, and they are worth as much as the one that
did:

* **refit is not cheaper than rebuild here.** A BVH refit is cheap because the primitives did not
  move; here every leaf *is* a ray. 0.4 s against 0.4 s.
* **importance sampling of the magnitude points the wrong way.** `p ~ 1/|det J|` is the principled
  density - it is the magnification, "sample where the image is bright" - and it is singular exactly
  at the fold. It still loses: its median sample sits 4.29 from the nearest fold against 1.09 for
  uniform in `u`, and its brackets are three times wider. `|det J|` is *smallest* in the far field
  and *largest* near the critical curve, so the mass lands far from the folds, and a density that
  diverges on a measure-zero set carries no mass there. A coordinate change wins because `u` is the
  analytic coordinate in which the fold density is uniform - ReSTIR exists because a renderer has no
  closed form for its integrand, and here we do.

What did transfer is instancing, and exactly: under `x -> m x`, `lambda -> m lambda` the geodesic
equation is unchanged, so `det J(b; m) = det J(b/m; 1)` and an index built at `m = 1` answers for
every mass with zero rays (bit-identical with `dt` and `D` scaled, wrong by a factor of `3.9`
without).
The camera distance is *not* a scale symmetry: the fold count is 3 at `D = 120`, `800` and `3200`,
but the positions move by up to `0.6` in `u`.

Full numbers: [`results/lab-04-fold-index.md`](results/lab-04-fold-index.md). The mapping of all
eight OptiX program types onto this codebase, and the argument for why a neural denoiser has
nothing to denoise here, are in [`docs/ray-tracing-pipeline.md`](docs/ray-tracing-pipeline.md).

## The trap that cost a day

The force in Cartesian form is `a = -3 h^2 x / r^5` with `h = |x cross v|` a conserved quantity.
Every ray has its own `h`, so a naive linearisation treats `h` as a constant and drops `dh`. The
tangent map then disagrees with finite differences by a factor of **2.8** near the hole:

| | det J (b = 20M) |
|---|---|
| finite differences | -102.53 |
| tangent map, `dh` dropped | -343.62 |
| tangent map, `dh` included | -102.53 |

The missing term is `dh = (dL . (dx cross v + x cross dv)) / h` with `da/dh = -6 h x / r^5`. With it,
tangent and finite differences agree to `4e-5`, and finite differences become the less accurate of
the two. This is the general hazard of linearising a force that depends on a conservation law, and
it is the reason `tests/test_tangent.py` cross-validates the two methods instead of trusting either.

## What we inherited, and what we refused

This project's second half is a transfer from
[`teerthsharma/caustic`](https://github.com/teerthsharma/caustic) - a dynamical-systems programme
aimed at language models, which studies the Jacobian of a transformer's token transport map, its
cocycle, and the non-injectivity that follows. Full note: [`docs/inherited-from-caustic.md`](docs/inherited-from-caustic.md).

| they have | we have |
|---|---|
| layer Jacobian `J_l(t)` | ray differential `d beta / d theta` |
| cocycle along a token sequence | tangent propagator along affine parameter |
| Benettin QR, `log abs R_ii` | the same algorithm, replacing finite differences |
| direction death (`log abs R -> -690`) | fold crossing (`det J -> 0`, sign flip) |
| Oseledets filtration as persistence bars | sheet stratification by winding number |
| injectivity audit with contrast/paraphrase controls | collision audit with free-space calibration |
| derived structure becomes the data structure | `(det J, sheet, fold)` becomes the image representation |

Refused: their map (learned, discrete, no metric, no conserved quantities), the epistemic status of
their exponents (they state plainly that Oseledets' hypotheses are unverified - ours are exact via
the geodesic deviation equation), and their results (0.995 AUROC is a claim about language models;
importing it here would be dishonest).

## The case against Limence

A brand that will not name its limits is advertising. These are the strongest attacks on this
project, written the way a hostile reviewer would write them, each with a verdict.

| the attack | verdict | the answer |
|---|---|---|
| "It is a black hole tracer with a philosophy sticker." | **conceded** | 99 % of the code is one Schwarzschild lens; instance #2 is a sixty-line height field. Generality is a claim with one proxy behind it. |
| "41 rays against `4.1×10⁸` is a strawman." | **conceded** | Nobody brute-forces folds by sampling every pixel. The honest baseline is the fold index: `113` rays and `65.6 s` against `0` rays and `48 ms`. That is `1 367×`, not `10⁷×`. |
| "The mathematics is from 1976." | **conceded** | Berry, the Maslov index, Johnson et al. 2020, Veach 1997. `results/lab-05-veach.md` exists to record it. Ours is four things, listed above. |
| "0.87 % multi-image means the framework covers 0.87 % of the picture." | **answered, in part** | On the other 99.13 % a single-valued model is provably right. But if the picture *is* the 0.87 %, knowing where it is does not help you render it — and Limence does not render it. |
| "Sub-liminal folds: you defined the hard cases away." | **answered, in part** | The inequality is about labelability, not importance. A sub-pixel fold can still carry energy; the certificate says no sampler at that resolution can label it. Integrate across it instead. |
| "There is no benchmark." | **open** | There is none. No dataset, no baseline model, no comparison against a neural renderer. This is the hole, and no certificate table closes it. |

**What this project will not claim:** that it renders anything; that a certificate replaces
sampling *inside* a fold; that sub-liminal folds do not matter; that generality beyond two
instances has been demonstrated.

## The ledger

A page of only wins is not evidence, so the failures stay in the record.

**Established, with a command each.** The image count is `floor(turning/π)`
(`lab/lab04`); the fold is where that count changes, and finding it by root costs
`41` rays against `4.1×10⁸` (`lab/lab04`); about `0.87 %` of the screen is
multi-valued (`lab/lab05`); `2 of 5` folds are above one pixel at `2°` and 1080 px
(`lab/lab06`); the certificate bounds the count in `48 ms` where tracing needs
`65.6 s` (`lab/lab07`); a grazing height field goes through the same five
functions with order `2.000` and `|det J| → ∞` (`lab/lab09`).

**Falsified.** The week-one hypothesis was that symplectic integrators conserve
image flux where RK4 leaks it. They do not: the Liouville volume of the `4×4`
phase-space Jacobian is `1.000000` for both, and the rendered image is unchanged.
What survives is narrower - conservation and geometry are different things, and
the picture depends on the second, not the first.

**Open.** See *the case against*, above: there is no benchmark. The experiment that would
turn the framework into a result: take an occlusion-heavy dataset, compute certificates for
the observation map, and compare a model trained on the image against one trained on
`image × |det J|` with the count and the normalisation supplied.

## Tests

```bash
python -m pytest -q      # 93 passed, and the same 93 against an installed wheel
```

Every claim above is pinned: convergence orders, roundoff conservation for the symplectic pair,
`det J = 1` in free space, tangent-vs-finite-difference agreement, `b_c = 3 sqrt(3)`, capture vs
escape on either side of the shadow, and the injectivity calibration.

The kernels are pinned from the other side: **bitwise** equality for the batched numpy kernel,
identical step counts and fates for numba and C with a stated tolerance on `x`, a checksum that
catches one flipped bit in a `.lmnb`, and a node process that proves the JS reader sees the same
values Python wrote. CI runs the matrix on Linux, macOS and Windows for Python 3.10 and 3.13,
a wheel-only install, the C backend against gcc, and the JS reader — `.github/workflows/ci.yml`.
`bench.yml` runs `asv continuous` with a 25 % regression factor as a gate.

## Read this first

* [`docs/explained.md`](docs/explained.md) - the whole project from scratch, with the maths, for someone who has not seen any of it
* [`docs/design.md`](docs/design.md) - the system design: modules, interfaces, invariants, decisions, failure modes
* [`docs/inherited-from-caustic.md`](docs/inherited-from-caustic.md) - what was borrowed and what was refused
* [`docs/ray-tracing-pipeline.md`](docs/ray-tracing-pipeline.md) - the OptiX pipeline, BVH/CLAS build and update, ReSTIR, and neural denoising, mapped onto this codebase and measured
* [`docs/gaussians-to-physics.md`](docs/gaussians-to-physics.md) - the physics-engine question

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m limence.bench        # the six tables
python -m pytest -q                       # the physics
PYTHONPATH=src python scripts/figures.py  # the GIFs
PYTHONPATH=src python scripts/animations.py # the two SVGs in this README
python lab/lab04_fold_index.py           # the fold index, ~8 min
```

## Can a Gaussian scene become a physics asset?

Second question this repo answers, with a real engine rather than an argument.
Full note: [`docs/gaussians-to-physics.md`](docs/gaussians-to-physics.md), raw output:
[`results/physics.md`](results/physics.md).

A 3DGS scene is a radiance description: means, covariances, opacities. An engine
wants closed geometry, mass, centre of mass, inertia, friction. The conversion is
`density field -> iso-surface -> convex decomposition -> exact mass properties`,
and the measurements say the ranking of what matters is the opposite of what a
renderer optimises:

| what changes | by how much | measured how |
|---|---|---|
| convex decomposition (does the hole survive?) | **yes/no** | ball through a torus: rests on top (z = 0.64) vs falls through (z = 0.14) |
| exact mass properties | up to **2.4x** wrong inertia | box proxy of a torus: I = 0.696 vs 0.296 |
| scale calibration (the iso-level) | up to **27x** wrong volume | 1 sigma vs 3 sigma of the same splat |
| the visual mesh | nothing | settle height identical to 4 decimals for every representation |

Two things worth carrying away. First, **a settle test lies**: every
representation of a cylinder comes to rest at 0.4999 m, so the check that looks
obvious cannot see a 1.7x inertia error. Second, **MuJoCo treats a mesh geom as its
convex hull**, so a perfectly watertight 1152-triangle torus is a solid puck to
the engine - the fix is decomposition, and decomposition is a statement about which
contacts exist, not about fidelity.

## Roadmap

| next | question |
|---|---|
| Kerr | Carter constant, frame dragging; does the fold structure survive rotation? |
| variational vs finite differences | replace the last remaining FD call, then the Liouville test can resolve what it currently cannot |
| cost-matched comparison | the whole integrator question at equal floating-point work, not equal `dt` |
| inverse design | prescribe the magnification field, solve Monge-Ampere for the mass, render forward to check |
| certified bounds | interval arithmetic through the integrator, per-pixel error bars instead of point estimates |

## References

* Gralla and Lupsasca, *The Null Geodesics of the Kerr Exterior*, https://arxiv.org/abs/1910.12881
* Cunha and Herdeiro, *Shadows and strong gravitational lensing: a brief review*, https://arxiv.org/abs/1801.00860
* James et al., *Gravitational Lensing by Spinning Black Holes ... and in the Movie Interstellar*, https://arxiv.org/abs/1502.03808
* FANTASY, *symplectic geodesic integrator for arbitrary metrics*, https://arxiv.org/abs/2010.02237
* GRRT codes audited by this line of work: GRay https://arxiv.org/abs/1303.5057, RAPTOR I https://arxiv.org/abs/1801.10452, RAPTOR II https://arxiv.org/abs/2007.03045, Odyssey https://arxiv.org/abs/1601.02063, GYOTO 2.0 https://arxiv.org/abs/2311.18802
* Igehy, *Tracing Ray Differentials*, https://graphics.stanford.edu/papers/trd/
* Benettin et al., *Lyapunov characteristic exponents for smooth dynamical systems* (the QR algorithm)
* Schwartzburg et al., *High-contrast computational caustic design* (the Monge-Ampere connection)

## License

MIT.
