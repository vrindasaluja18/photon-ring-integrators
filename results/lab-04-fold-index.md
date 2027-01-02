# Lab 04 — the fold is a thin target

Labs 01 and 02 made one ray cheap. This one asks a different question: **given a
budget of rays, how many folds can you actually find?** The answer depends almost
entirely on the coordinate you sample the screen in, and the ratio is not a
constant factor - it is exponential.

```bash
python lab/lab04_fold_index.py        # ~9 min, numpy only
```

**Machine.** AMD EPYC 9B14, 2 physical cores / 4 logical, numpy 2.6.0, Python
3.13. Camera at `D = 800`, `dt = 0.5` unless stated, `M = 1`, screen
`u = log(b/b_c - 1) ∈ [-12, 1.047]`.

| claim | the number that settles it |
|---|---|
| a uniform screen grid cannot see the folds | 1 bracket, 8.9 wide, for 64 rays |
| the same budget in `u` sees them | 3 brackets, 0.21 wide, for 64 rays |
| the cost to place every fold to `1e-3` | 4.1e8 rays against 41 |
| folds are evenly spaced in `u` | 3.19 ± 0.03 over three gaps |
| the index prunes | 61 of 64 leaves |
| refit is not cheaper than rebuild | 0.4 s against 0.4 s |
| mass instancing is exact | bit-identical, zero rays |
| the audit's collisions are cross-sheet | **0 of 59** |

## 1. Where the folds are

`det J = 0` at the sky is a fold: the screen map is singular there, the
magnification `1/|det J|` diverges, and one pixel of screen is squeezed onto a
curve. Solving for the zeros with `limence.foldtree` (a 4096-ray scan, then bisection
to `|du| < 1e-4` with 18 more rays):

| fold | `u` | `b` | gap to next |
|---:|---:|---:|---:|
| 0 | -13.049 | 5.19615257 | 3.214 |
| 1 | -9.834 | 5.19643109 | 3.148 |
| 2 | -6.686 | 5.20302476 | 3.204 |
| 3 | -3.483 | 5.35581780 | - |

**The gaps are constant.** In `b` the folds are at 5.19615, 5.19643, 5.20302,
5.35582: the first two differ in the seventh decimal. In `u` they are 3.19 apart,
which is what makes the density

```
    dn/db  =  1 / (3.19 (b - b_c))
```

divergent at the critical curve. A grid that is uniform in `b` therefore has a
resolution that is *exponentially* coarse where the folds are.

The spacing is close to `pi` (3.14159) and we do not have a derivation for it, so
it is recorded as a measurement, not a theorem. The 1.5 % excess is not numerical
error either: at `dt = 0.5` the gaps are 3.465 / 3.214, at `dt = 0.125` they are
3.214 / 3.148 / 3.204 - they converge to about 3.19 and stop.

### The integrator, not the sampler, limits the deepest fold

| `dt` | folds found | positions |
|---:|---:|---|
| 0.5 | 3 | -10.16194 -6.69649 -3.48259 |
| 0.25 | 4 | -14.15161 -9.86128 -6.68719 -3.48259 |
| 0.125 | 4 | -13.04880 -9.83439 -6.68625 -3.48259 |

At `dt = 0.5` the fold at `u ≈ -13` is not merely misplaced, it is **absent**, and
its position is still moving by 1.1 between `dt = 0.25` and `dt = 0.125`. Near the
critical curve a ray lingers for an affine time that diverges logarithmically, so
the step size that resolves the trajectory has to shrink with it. This is a limit
of the intersection program, and no amount of sampling intelligence can see past
it - which is why the sampler comparison below uses the window `u >= -12`, where
`dt = 0.5` is converged.

## 2. What a screen grid finds

Same rays, same code, two coordinates. `folds` counts sign changes between
consecutive samples; `resolved` counts folds whose bracket is narrower than `0.5`
in `u` (a sixth of the spacing); `median bracket` is the median width over the
brackets that exist.

| strategy | rays | folds | resolved | median bracket (u) | median distance to a fold (u) |
|---|---:|---:|---:|---:|---:|
| uniform in `b`, n=64 | 64 | 1 | 0 | 8.904 | 3.836 |
| uniform in `b`, n=256 | 256 | 1 | 0 | 8.904 | 3.836 |
| uniform in `b`, n=1024 | 1024 | 1 | 0 | 8.904 | 3.836 |
| uniform in `b`, n=4096 | 4096 | 3 | 1 | 0.689 | 3.836 |
| uniform in `u`, n=64 | 64 | 3 | **3** | **0.207** | **1.089** |
| uniform in `u`, n=256 | 256 | 3 | 3 | 0.051 | 1.095 |
| uniform in `u`, n=1024 | 1024 | 3 | 3 | 0.013 | 1.086 |
| uniform in `u`, n=4096 | 4096 | 3 | 3 | **0.003** | 1.088 |
| importance `p ~ 1/abs(det J)^0.5` | 4352 | 3 | 3 | 0.010 | 3.869 |
| importance `p ~ 1/abs(det J)` | 4352 | 3 | 3 | 0.051 | 4.287 |
| fold index, n=16 | 47 | 3 | 3 | **8e-4** | 4e-4 |
| fold index, n=32 | 60 | 3 | 3 | 8e-4 | 4e-4 |
| fold index, n=64 | 89 | 3 | 3 | 8e-4 | 4e-4 |

Three readings.

**Counting brackets is not enough; the width is the resolution.** At 4096 rays
uniform in `b` the grid "finds" all three folds - inside brackets up to 4.7 wide,
which is more than the spacing, so a bracket cannot say how many folds it holds.
A bracket is a claim; its width is what the claim is worth. `foldtree.query`
reports `width` for exactly this reason.

**Importance sampling of the magnitude points the wrong way here.** `p ∝ 1/|det J|`
is the principled density - `1/|det J|` is the magnification, so it is literally
"sample where the image is bright". It is also singular exactly at the folds. It
still loses: the median sample sits 4.29 from the nearest fold, against 1.09 for
uniform in `u`, and its brackets are three times wider than uniform-in-`u` at the
same budget (0.010 against 0.003).

The reason is measure, not luck. `|det J|` is *smallest* in the far field
(`|det J| ≈ 100` at `u = 1`) and *largest* near the critical curve (`1e9`), so
`1/|det J|` puts almost all of its mass on the far field. The singularity at the
fold is real but the fold is a point: a density that diverges on a measure-zero
set carries no mass there. This is the sharpest form of the ReSTIR lesson available
in this problem - the integrand has to be large on a *region* for resampling to
find it, and the fold set is a discrete set of points, not a region.

Which is why the coordinate change wins and has to win: `u` is the analytic
coordinate in which the fold density is uniform, and no density estimated from
samples can beat the closed form for the thing you are trying to find. ReSTIR
exists because a renderer has no closed form for its integrand. Here we do.

**Reuse is where the saving is.** `query` reuses the tree's brackets: the coarse
pass decides *where* to look and the bisection refines only there. That is the
reservoir in the only form this problem needs, and it is what turns 10^8 into 41.

### The budget, computed from the resolution

To place a sample within `|du| <= 1e-3` of every fold:

| strategy | rays | why |
|---|---:|---|
| uniform in `b` | 408 659 426 | `Δb <= (b - b_c) × 1e-3` at the deepest fold |
| uniform in `log(b/b_c - 1)` | 13 046 | `Δu = 13.05 / 1e-3` |
| the fold index | **41** | `k × log2(span / tol)` = `3 × 14` |

## 3. What the index costs

| operation | rays | cost | note |
|---|---:|---:|---|
| `build(n=64)` | 65 | 0.4 s | traces the grid, derives the enclosures |
| `refit` | 65 | 0.4 s | **the same cost as build** |
| `instance(m=2)` | **0** | 0.02 ms | no rays at all |
| `query(tol=1e-4)` | 18 | 12 s | bisection in lockstep over brackets |

Traversal statistics for `n = 64`, root to leaves:

| level | nodes | pruned | why |
|---|---:|---:|---|
| 6 (root) | 1 | 0 | everything is under it |
| 5 | 2 | 0 | both halves hold a fold |
| 4 | 4 | 1 | |
| 3 | 8 | 5 | |
| 2 | 16 | 13 | |
| 1 | 32 | 29 | |
| 0 (leaves) | 64 | **61 (95 %)** | one leaf per fold, and nothing else |

**Refit is not cheaper than rebuild, and that is the finding.** A renderer's refit
is cheap because the primitives did not move, so no intersection work repeats. Here
every leaf *is* a ray: re-deriving an enclosure means re-tracing it. What the refit
buys is comparability - the same grid, the same brackets, so two answers can be
differenced - not time.

**Instancing is exact.** Under `x -> m x`, `lambda -> m lambda` the geodesic
equation is unchanged, so `det J(b; m) = det J(b/m; 1)` and an index built at
`m = 1` answers for every mass with zero rays:

| comparison | max relative difference |
|---|---:|
| `m = 2`, `dt` and `D` scaled by 2 | **0** (bit-identical) |
| `m = 2`, `dt` and `D` left alone | 3.9 |

The camera distance is **not** a scale symmetry, and the measurement says so: the
fold count is 3 at `D = 120`, `800` and `3200`, but the positions move by up to
`0.6` in `u` (`-10.765` at `D = 120`, `-10.154` at `D = 3200`). An index can be
instanced across mass and must be rebuilt across camera distance.

## 4. Are the collisions on the same sheet?

The README claimed that the photons the lens doubles up are on different sheets,
"which is a feature". The audit never checked that, because it had no sheet label.
With `limence.sheets` (fold count from the outside in) it can:

| texel (rad) | adjacent pairs | same sheet | different sheet | far pairs | same sheet | different sheet |
|---|---:|---:|---:|---:|---:|---:|
| 1e-04 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2e-04 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4e-04 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8e-04 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2e-03 | 2 | 2 | 0 | 0 | 0 | 0 |
| 4e-03 | 58 | 58 | 0 | 1 | 1 | 0 |

**Every collision is on the same sheet: 0 of 59.** So the audit's far-collision
column measures lost resolution near a fold, not multiplicity, and the claim in the
README was wrong. Two further observations make it worse rather than better: at a
`4e-3` texel the texel is 29 times the screen spacing, so collisions are guaranteed
whatever the lens does; and the multiple images do exist, but they live in the
annulus above `b_c` where 160 uniform rays never go - which is section 2's finding
wearing a different hat.

The fix is not a better texel size. It is to sample where the folds are, label the
sheets from the resulting fold list, and only then ask whether a pair is a defect.

## 5. What this does not prove

* **Completeness.** Bisection certifies that a reported zero exists (opposite signs
  at the bracket ends, intermediate value theorem). Nothing certifies that no zero
  was missed. What is guaranteed is the sampling statement: with samples `delta`
  apart in `u`, every pair of folds separated by more than `2 delta` is found. The
  enclosure `[min, max]` of a node's samples bounds `det J` *at the samples*, not
  between them, and calling that a certificate would be a lie.
* **Anything about Kerr.** The screen here is axisymmetric, so the fold set is a
  set of rings and the index is one-dimensional. The 2-D version - where the
  enclosure has to be a box in `(theta_x, theta_y)` - is not built.
* **Speed.** The measured cost is 6400 steps times a few hundred numpy operations.
  The interesting change in this lab is the number of rays, not the speed of one;
  lab 02 already established where a compiled kernel stops paying.

## Files

`results/lab04/folds.csv`, `dt_check.csv`, `samplers.csv`, `index.csv`,
`sheets.csv`; figures `results/figures/fig6_fold_scan.png`,
`fig7_audit_sheet.png`; the two README animations come from
`scripts/animations.py` and use the same numbers.
