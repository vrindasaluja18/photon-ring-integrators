# Lab 05 — the thesis maths behind the sampler

Labs 01 and 02 made a ray cheap; lab 04 counted the rays a fold costs. This lab
goes back to the mathematics all of that is an instance of: Eric Veach's
dissertation, *Robust Monte Carlo Methods for Light Transport Simulation*
(Stanford, 1997). Three of its chapters decide questions this repository had
already answered by measurement, and one of them says we got the explanation
wrong.

`docs/veach-map.md` is the full chapter-by-chapter map. This file is the
measurement under it.

```bash
PYTHONPATH=src python lab/lab05_veach.py       # ~3 min, needs scipy
```

**Machine.** Same as lab 04. Camera at `D = 800`, `M = 1`, `u = log(b/b_c - 1)`.
The referee for every winding number here is DOP853 at `rtol = 1e-12`, with the
swept angle `dφ/dλ = h/r²` integrated as a seventh equation rather than summed
from positions.

| claim | the number that settles it |
|---|---|
| the folds are a closed-form lattice, not a search | `u_k = C - kπ`, `C = ln[216(7-4√3)] = 2.74136` |
| certified by two rays per fold, against lab 04's 1425 | 2 vs 1425 |
| a fold is where the total turn is a multiple of π | offsets agree to `9.2e-3` in units of π |
| the spacing is π, and lab 04's 3.19 is the kernel | local `dα/du = -0.99904` → spacing `3.1446` (`+0.10 %`) |
| one technique can be 4.45σ on the pixel integral | and the balance heuristic is `0.694σ` |
| theorem 9.2 is not violated | 12 of 12 rows inside the bound |

## 1. The fold lattice is a closed form

Lab 04 measured the folds at `u = -13.049, -9.834, -6.686, -3.483`, found the
gaps constant at `3.19 ± 0.03`, noted that this is close to `π`, and recorded
that there was no derivation. There is one, and it is Bozza's strong-deflection
limit written in the coordinate lab 04 chose. The total turn of a ray with
impact parameter `b` is

```
    ψ(b)  =  -ln(b/b_c - 1) + ln[216 (7 - 4√3)]
          =  -u + C                        C = 2.74136
```

and a fold is where the map onto the sky is singular, which for an axisymmetric
camera is `sin ψ = 0`, i.e. `ψ = kπ`. Therefore

```
    u_k  =  C - k π
```

with no free parameter and no sampling. Predicted, then certified by tracing the
two rays at `u_k ± 0.15` and asking whether `det J` changes sign between them —
the same intermediate-value certificate lab 04 insists on, and the only part of
this that costs a ray:

| `k` | `u_k` | `b_k` | `det J(u_k - 0.15)` | `det J(u_k + 0.15)` | certified |
|---:|---:|---:|---:|---:|---|
| 2 | −3.54182 | 5.34663556 | +1.742e+05 | −5.460e+04 | yes |
| 3 | −6.68342 | 5.20265539 | −3.176e+06 | +2.471e+06 | yes |
| 4 | −9.82501 | 5.19643344 | +5.414e+07 | −6.635e+07 | yes |
| 5 | −12.96660 | 5.19616457 | +2.816e+09 | +3.197e+09 | **no at `dt = 0.25`** |
| 5 | −12.96660 | 5.19616457 | −1.299e+09 | +1.517e+09 | yes at `dt = 0.0625` |
| 6 | −16.10819 | 5.19615295 | −6.044e+10 | −7.222e+10 | no at `dt = 0.0625` |

Against the index, on the same window: `foldtree.build(n=1400)` plus
`query(tol=2.5e-4)` returns `[-14.1517, -9.8613, -6.68719, -3.48262]` for **1425
rays**, and its deepest answer is not a fold at all (section 2). The lattice
costs **2 rays per fold** and needs no coarse scan, no enclosure, no pruning.

Read the two "no" rows as the same finding as lab 04's, one axis over. At
`k = 5` the *predicted* position brackets a sign change at `dt = 0.0625` while
the *searched* position at `dt = 0.25` was 1.19 away in `u`; at `k = 6` neither
`dt = 0.0625` nor the prediction resolves it. The limit on how deep the folds
can be followed is the intersection program, and the closed form does not move
it.

**Why this matters beyond Schwarzschild.** Lab 04's argument for the index was
that `u` is "the analytic coordinate in which the fold density is uniform". The
lattice says something stronger and less comfortable: in this metric the fold set
is *known*, so the acceleration structure is doing work that the physics already
did. The index is the right tool for Kerr, where the foliation by `u` does not
exist — not for here.

## 2. A fold is where the total turn is a multiple of π

The lattice above follows from `ψ = -u + C`. That identity can be checked
without any sampling, at the three folds the index found, using the DOP853
swept angle:

| `u` | swept (DOP853) | `C - u` | difference | swept / π | offset / π |
|---:|---:|---:|---:|---:|---:|
| −9.86130 | 12.601858 | 12.602663 | −0.00080 | 4.011296 | +1.13e-02 |
| −6.68719 | 9.432326 | 9.428556 | +0.00377 | 3.002403 | +2.40e-03 |
| −3.48262 | 6.289920 | 6.223980 | +0.06594 | 2.002144 | +2.14e-03 |

Each fold sits on a multiple of π, and the residual is the same to `9.2e-3` in
units of π — the finite-camera legs, not a defect. The closed form for the turn
is right to `0.006 %` at `u = -9.86`, `0.04 %` at `u = -6.69`, and `1 %` at
`u = -3.48`, which is the outer edge of the strong-deflection expansion's useful
range, and why the lattice is offered for `u < -4` only. Since
consecutive folds differ by exactly π of turning and `dψ/du = -1`, the spacing in
`u` is π. The fourth ray the index reported, `u = -14.1517`, lands at
`5.30951 π`: an offset of `0.31 π` from the lattice. It is a mislocated ray, not
a fold, and this is the cheapest possible audit of an index answer.

## 3. The 1.5 % excess over π is the kernel, not the geometry

Spacing is `π / |dα/du|`, so the excess is a statement about the slope. Measured
five ways on the same pair of rays:

| method | interval | `d(swept)/du` | `π / |slope|` | vs π |
|---|---|---:|---:|---:|
| DOP853 `rtol=1e-12` | −11.0 … −9.83 | −0.99802 | 3.14782 | **+0.20 %** |
| DOP853 `rtol=1e-12` | −9.83 … −8.0 | −0.99904 | 3.14462 | **+0.10 %** |
| DOP853 `rtol=1e-12` | −13.05 … −9.83 | −0.99272 | 3.16464 | +0.73 % |
| RK4 `dt=0.25` | −13.05 … −9.83 | −0.83566 | 3.75942 | +19.67 % |
| RK4 `dt=0.125` | −13.05 … −9.83 | −0.97736 | 3.21436 | +2.32 % |
| RK4 `dt=0.0625` | −13.05 … −9.83 | −0.99165 | 3.16805 | +0.84 % |
| RK4 `dt=0.03125` | −13.05 … −9.83 | −0.99265 | 3.16486 | +0.74 % |

Two things are visible. The local slope is `-0.999`, so the spacing is π to
0.1 % — the geometry. And the fixed-step kernel at `dt = 0.125` — the setting
lab 04 measured `3.19` with — is `2.3 %` low in the slope, which is the `1.5 %`
in the spacing. The remaining `+0.7 %` at the wide interval is a secant over a
factor of 25 in `b - b_c`, not a discretisation: DOP853 agrees with RK4
`dt=0.03125` there to four digits.

So lab 04's sentence "the 1.5 % excess is not numerical error either" is wrong,
and the corrected statement is better: the spacing is π, the kernel is what
pushes it up, and the reason is exactly the one lab 04 already gives for the
missing deepest fold — a near-critical ray lingers at `r = 3` for a logarithmically
divergent affine time, and a fixed step integrates the *phase* badly even when it
integrates the *position* acceptably.

## 4. The pixel integral: which estimator, and what the bound allows

Fold finding is a root search, so multiple importance sampling does not apply to
it. Rendering does: the flux through a pixel is an integral over the sky,

```
    I  =  ∫ 2π L(ψ) sin ψ dψ   =   ∫ f(b) db,      f = 2π L(ψ(b)) sin ψ |dψ/db|
```

and a lensed camera has three natural techniques for it: sample the footprint
(uniform in `b`), sample the sky (uniform in `ψ`, which here is uniform in `u`,
because the strong-deflection map is affine), and sample the source (uniform in
`L`). This is Veach's glossy-highlight problem with the lens's demagnification in
the role of the surface roughness.

The table is exact, not sampled: variances are computed by quadrature on the
closed-form map, so there is no Monte Carlo noise in it. One sample per
technique, three techniques, so `N = 3` and theorem 9.2 allows

```
    Var[balance]  ≤  Var[best]  +  (1 - 1/3) I²
```

| pixel at `u_fold + ` | `σ` (rad) | `I` | footprint | sky | source | balance | cutoff | bound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −0.4 | 0.02 | 8.750e−02 | 4.451 | 4.354 | 0.033 | 0.315 | 0.212 | 0.817 |
| −0.4 | 0.20 | 8.664e−01 | 1.151 | 1.061 | 0.329 | 0.394 | 0.394 | 0.880 |
| −0.4 | 1.00 | 2.236e+00 | 0.912 | 0.605 | 0.618 | 0.401 | 0.401 | 1.016 |
| 0.0 | 0.02 | 2.602e−03 | 4.064 | 3.962 | 0.755 | 0.694 | 0.679 | 1.112 |
| 0.0 | 0.20 | 2.493e−01 | 0.826 | 0.761 | 0.746 | 0.364 | 0.365 | 1.106 |
| 0.0 | 1.00 | 1.362e+00 | 0.648 | 0.514 | 0.586 | 0.316 | 0.316 | 0.965 |
| +0.4 | 0.02 | 8.595e−02 | 4.449 | 4.354 | 0.034 | 0.315 | 0.212 | 0.817 |
| +0.4 | 0.20 | 8.511e−01 | 1.064 | 1.063 | 0.336 | 0.379 | 0.379 | 0.883 |
| +0.4 | 1.00 | 2.205e+00 | 0.383 | 0.611 | 0.624 | 0.302 | 0.302 | 0.902 |
| +1.0 | 0.02 | 1.869e−01 | 4.449 | 4.353 | 0.009 | 0.314 | 0.210 | 0.817 |
| +1.0 | 0.20 | 1.850e+00 | 1.046 | 1.012 | 0.092 | 0.342 | 0.343 | 0.822 |
| +1.0 | 1.00 | 4.679e+00 | 0.163 | 0.209 | 0.187 | 0.077 | 0.077 | 0.833 |

(The pixel at offset 0 straddles a fold, where `sin ψ` vanishes and the integrand
nearly does: `I = 2.6e-3` against `8.8e-2` one pixel away. That is why the
relative errors in that row are the worst in the table for every technique.)

Three readings.

**The bound holds, and it is the useful sentence.** The worst single technique in
this table is `4.45σ`; the balance heuristic, which is what you get for free when
you cannot know in advance which technique will win, is `0.694σ` worst case. No
row violates theorem 9.2. That is what "provably close to optimal" is worth in
practice: not better than the best technique, but within a fixed additive term of
it, without having to know which one that is.

**MIS beats all three techniques in 4 of 12 rows** (e.g. `0.077` against `0.163`,
`0.209`, `0.187` at the far pixel with a broad glow), which is the part of the
theorem that surprises people: the combination is not a compromise between the
techniques, it can be better than every one of them.

**And when one technique is nearly proportional to the integrand, the balance
heuristic's gap is visible**: `source` reaches `0.009` while `balance` sits at
`0.314`. This is the low-variance regime Veach analyses in §9.2.3, and the cutoff
heuristic — drop any technique whose density is below `α` times the maximum, then
renormalise — recovers most of it, `0.314 → 0.210` at `α = 0.1`. Nothing else in
this table needs the power heuristic.

What the table cannot show is the thing that matters most for a lensed camera:
technique "sky" is only a technique at all because the map is invertible on a
sheet. Sampling the sky means choosing *which* preimage to push forward — the
sheet index — and with it the problem becomes a discrete one, where the balance
heuristic is not merely good but optimal (theorem 9.4). `limence.sheets` is that
label. The full argument is in `docs/veach-map.md` §4.

## 5. What this lab does not prove

* **Nothing about Kerr.** Every closed form here collapses to `ψ = -u + C` because
  Schwarzschild is one-parameter and axisymmetric. Kerr has no `u`, no lattice,
  no `C`, and the fold set is a curve in `(θx, θy)`.
* **Nothing beyond the critical curve.** `ψ = -u + C` is the strong-deflection
  limit; at `u > -5` (the Einstein ring of this camera) it is `0.06` off, and the
  primary image needs the real map. The lattice is a statement about folds, and
  the folds live where the limit holds.
* **Nothing about MIS in 2-D.** The table is a one-dimensional reduction of the
  pixel integral. The balance heuristic's weight needs every technique's density
  at the sampled point, and in the full problem the sky technique's density is a
  sum over sheets — see `docs/veach-map.md` §4.3 for why that sum is finite and
  how fast it converges.
* **No estimator was shipped.** `src/limence` still has no renderer, and this lab
  argues that in Schwarzschild it does not need one: the closed form beats any
  sampler, which is the same conclusion lab 04 reached from the other side.

## Files

`results/lab05/lattice.csv`, `integrator.csv`, `estimators.csv`. The map from the
dissertation to this repository is `docs/veach-map.md`.
