# Lab 06 — which folds are blind, and why the search was never needed

Lab 04 built an index over rays and showed that it beats any sampling of the
screen. This lab takes the two questions that come after it:

1. **Is the fold locus searchable in closed form?** Yes. A fold is where the
   photon has turned through `nπ` about the hole, and the turning is a
   one-dimensional integral. Every fold is then a root of a monotone function:
   one quadrature, zero rays.
2. **Which of those folds can a detector actually see?** Far fewer than are
   there. Each photon-ring order is `e^-π = 0.0432` narrower than the one
   outside it, so at a fixed resolution the fold set is blind beyond the second
   or third order — and blindness is an inequality, not something a sampler can
   fix.

```bash
python lab/lab06_blind_folds.py        # ~70 s, needs scipy
```

**Machine.** AMD EPYC 9B14, numpy 2.6.0, scipy, Python 3.13. Camera at
`D = 800`, `M = 1`, screen `u = log(b/b_c - 1)`.

| claim | the number that settles it |
|---|---|
| a fold is `turning = nπ` | traced folds sit at `2.0021π`, `3.0024π`, `4.0113π` |
| the locus is a root of an integral | 4 folds, **0 rays**, 48 ms |
| the index for the same answer | 113 rays, **65.6 s** |
| the formula is 1385× cheaper | and it cannot drift with `dt` |
| what a detector can see at 2°/1080 px | **2 of 4** folds are above one pixel |
| the zoom needed per order | `e^π = 23.1×` |
| rays to place every fold, uniform in `b` | 4.9e9 |
| the same, uniform in `u` | 131 000 |

## 1. The law

Null geodesics in Schwarzschild obey `(du/dφ)² = 1/b² − u² + 2u³` with
`u = 1/r`, so the angle swept between the asymptotes is

```
    turning(b) = 2 ∫₀^{u_max} du / √(1/b² − u² + 2u³)
```

twice the integral out to the perihelion `u_max`. Nothing about this is a ray
trace: it is a quadrature, and `turning` is monotone decreasing in `b` on
`(b_c, ∞)`. So the `n`-th fold is the root of `turning(b) = nπ`, and the
quadrature plus a bracketing root finder is the whole algorithm.

| `n` | `b` | `b − b_c` | `u = log(b/b_c − 1)` |
|---:|---:|---:|---:|
| 2 | 5.356958631 | 1.608e-01 | −3.47547 |
| 3 | 5.202680403 | 6.528e-03 | −6.67958 |
| 4 | 5.196433501 | 2.811e-04 | −9.82480 |
| 5 | 5.196164567 | 1.214e-05 | −12.96659 |

Four folds, 48 ms, no rays. The window is the one lab 04 used
(`u ∈ [−16, log 3]`), and the answer is the same set of rings that lab 04's
index and lab 05's bisection found — but nothing was sampled to find it.

### The residual, stated honestly

The *traced* folds do not sit at exactly `nπ`; they sit at `nπ + 2e-3 π`. The
formula is therefore an approximation whose error is a finite camera, not a
discretisation: the missing leg term is `2b/D = 0.0134 rad = 0.0043 π` at
`b = 5.36`, which is the size and sign of the offset (the traced folds are
`0.007` low in `u`, i.e. at slightly smaller `b`, exactly as that term predicts).

What is *not* an approximation is the structure. `C = ln[216(7 − 4√3)] = 2.74136`
in lab 05 is the linearisation of this same law, `turning ≈ C − u`, which is why
the lattice `u_k = C − kπ` exists at all and why it is only good for `u < −4`.

## 2. The bill

Same window, same tolerance (`1e-4` in `u`):

| method | rays | time |
|---|---:|---:|
| uniform in `b` | 4 882 633 743 | — |
| uniform in `u` | 130 987 | — |
| the fold index (build + bisect, `dt = 0.125`) | 113 | 65.6 s |
| the closed form (quadrature + root) | **0** | **48 ms** |

The index is 1385× more expensive *and* less accurate: its positions move with
`dt` and the deepest fold is `8.2e-2` off in `u` at `dt = 0.125`, while the
formula has no step size to get wrong. That is not a defect of the index — it is
a defect of *searching* for something that has a closed form. The index remains
the right tool when there is no integral to differentiate: Kerr, an inclined
camera, a metric with no separation of variables.

## 3. Which folds are blind

Blindness has nothing to do with brightness. The `n`-th ring is a genuine image
with genuine magnification — the fold *is* the bright part. It is blind because
it cannot be **separated** from its neighbour: consecutive folds are a factor
`e^-π` apart in `b − b_c`, so each order is 23× finer than the one outside it.

| `n` | ring width in `b` | 2°, 1080 px | 0.1°, 1080 px | 2°, 4096 px |
|---:|---:|---:|---:|---:|
| 2 (outermost) | unbounded | yes | yes | yes |
| 3 | 1.543e-01 | 5.97 px — **yes** | 119 px — yes | 22.6 px — yes |
| 4 | 6.247e-03 | 0.242 px — blind | 4.83 px — yes | 0.916 px — blind |
| 5 | 2.689e-04 | 0.0104 px — blind | 0.208 px — blind | 0.039 px — blind |

At a 2° field and 1080 pixels, **two of the four folds are above one pixel**;
at 4096 pixels still two; only a 20× zoom on the ring edge (0.1°) buys the
fourth. So the answer to "which fold is blind" is an inequality on the pixel
pitch, and it can be evaluated before any ray is traced.

This is also why lab 04's honest caveat matters — "three of the four folds sit
within a pixel of the shadow edge and cannot be separated at this resolution" —
and it explains why more sampling intelligence does not help: a sampler that
finds a fold it cannot resolve has found nothing a renderer can use.

## 4. What this says about learning

A learned surrogate is the right tool when the object you want has no closed
form. Here it has one, and the surrogate is strictly dominated:

- **cost** — inference is more expensive than 200 integrand evaluations;
- **accuracy** — a network trained on traced folds inherits the trace's `dt`
  error (`8e-2` at the deepest fold), where the quadrature is exact up to the
  camera leg;
- **data** — training needs exactly the rays the formula does not.

Where learning wins is the case this lab cannot solve: **Kerr**. There the screen
is not axisymmetric, the fold set is a 2-D curve rather than a set of rings, and
there is no `turning(b)` to differentiate. That is the honest target, and the
Schwarzschild law is the ground truth you would validate such a model against
before trusting it.

## 5. What this says about a BVH

There is no BVH to beat in this codebase: a BVH accelerates *intersection*
between rays and geometry, and in this metric there is no geometry, only an ODE
per ray. The structure that det J actually competes with is the fold index, and
it loses for the reason above — the locus is analytic, so a structure over rays
is a structure over an answer you already have.

The part of a renderer that det J genuinely accelerates is not traversal but
*allocation*: where to put the next sample, how many rays a pixel needs, and
when a footprint is sub-pixel. Section 3 is the sharpest version of that: the
fold set tells you when a structure is unnecessary, not how to traverse it.
