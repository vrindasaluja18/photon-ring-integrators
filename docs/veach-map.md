# What Veach's dissertation does for this repository

The book: Eric Veach, *Robust Monte Carlo Methods for Light Transport Simulation*,
Ph.D. dissertation, Stanford, December 1997.
<https://graphics.stanford.edu/papers/veach_thesis/thesis-bw.pdf>

This note is a map, not a summary. For every chapter it asks one question: *does
the mathematics here say something this repository does not already know?* The
answers come in four kinds, and the last is the one that saves the most wasted
work.

| kind | count | example |
|---|---:|---|
| already applied, under a different name | 4 | `det J` is a change of measure (§3.1) |
| applied differently than we described it | 1 | why `p ∝ 1/|det J|` loses (§2.5.2) |
| applicable, not applied | 5 | MIS over the sheet index (§9.2.4) |
| does not apply, and the reason is worth writing down | 3 | BSDF reciprocity (§5, §6) |

Measurements that back the new claims are in
[`results/lab-05-veach.md`](../results/lab-05-veach.md); the lab is
`lab/lab05_veach.py`.

---

## 1. The map

`src/limence` is 2 200 lines that compute one object and its derivative. The thesis is
430 pages about estimating integrals of exactly that kind of object. Where they
meet:

| thesis | what it establishes | here | status |
|---|---|---|---|
| §2.4.2 sampling; §2.5.1 use of expected values | a closed form beats a sampler | `foldtree.u_of_b`, and the fold lattice (§3 below) | **applied**, now with a proof |
| §2.5.2 importance sampling, `p ∝ f` | the zero-variance ideal | lab 04's `p ∝ 1/\|det J\|` experiment | **applied, described wrongly** (§2.3) |
| §2.6 uniform sample placement | stratification in the right coordinate | `u`-uniform grids | applied |
| §2.7.2 Russian roulette and splitting | spend effort where the contribution is | `dt`, `lam_max`, the deepest fold | **not applied** (§6) |
| §3.1 domains and measures; §3.B.5 radiometry as a ratio of measures | brightness is a Jacobian | `tangent.ray_differential` | applied, unnamed (§2.1) |
| §3.7.1 measurement equation | a pixel is `∫ f dμ` | `det J` as brightness | applied, unnamed |
| §3.7.3 / §4.6 importance and adjoint transport | the transpose of the transport operator | the Monge–Ampère inverse problem in the README | **not applied** (§7) |
| §7.A.2 invariance of basic throughput | `dA⊥ dΩ` is preserved along a beam | `phase_space_volume`, `det J = 1` at `M = 0` | applied, unnamed (§2.2) |
| §7.A.3 invariance of basic radiance (Abbe) | `L/n²` is preserved | `energy.observed_flux = g⁴` | applied, unnamed (§2.2) |
| §5.A Dirac distributions | how to state a density on a measure-zero set | "the fold is a point, not a region" | **not applied, and it is the right language** (§4) |
| §8.3.3 limitations of local path sampling | some sets cannot be sampled locally | the fold set | applies exactly (§4) |
| §9 multiple importance sampling | combine techniques, provably close to optimal | nothing | **not applied** (§5) |
| §10.4.1 efficiency-optimized Russian roulette | the right number of samples per technique | the coarse-scan/bisection split | **not applied** (§6) |
| §11 Metropolis light transport, §11.4.4 lens subpath mutations | walk the structure instead of rebuilding it | `instance`, `refit` | applies to Kerr only (§8) |
| §5, §6 non-symmetric scattering, reciprocity | how BSDF's break symmetry | — | does not apply (§9) |
| §10 bidirectional path tracing | light and sensor subpaths | — | does not apply (§9) |

---

## 2. Three things we already do, that have names

### 2.1 `det J` is a change of measure, and that is §3.1

The thesis spends §3.1 and Appendix 3.B on the fact that every radiometric
quantity is *a ratio of measures on the same physical event set*, and that a
renderer must therefore be explicit about which measure it is integrating over:
solid angle at a surface, projected solid angle, area on the film, area on a
light. Appendix 3.B.5 is the formal version of "brightness is a Jacobian".

`src/limence/tangent.py` is that, in one line of prose:

> Its determinant is the pixel footprint scaling: `|det J| = 1 / magnification`,
> and a sign change is a fold crossing (a caustic).

That is `dΩ_sky / dΩ_screen` — a Radon–Nikodym derivative between the screen
measure and the sky measure. Everything else in the repository is a consequence:
the audit's `compression` is the same derivative measured with finite
differences, `sheets.sheet_labels` is a labelling of the branches of the inverse
map, and the fold is where the derivative vanishes, i.e. where the two measures
stop being equivalent. Nothing needs changing. It is worth naming, because the
thesis's formalism is what tells you what to compute in Kerr: not "the
magnification", but the 2×2 Jacobian of `(θx, θy) → (βx, βy)`, which
`foldtree`'s extension note already anticipates.

### 2.2 `g⁴` is the invariance of basic radiance (§7.A.3), and `det J = 1` is throughput (§7.A.2)

`energy.py` states the physical law:

> Because `I_ν / ν³` is invariant along the ray (Liouville), the surface
> brightness a distant observer sees scales as `g⁴`, not as `g`.

Two named classical results are the same statement, and the thesis proves both:

* **§7.A.3, the invariance of basic radiance.** `L' = L/n²` is preserved as a beam
  travels through an optical system without loss (Abbe's law). For a gravitational
  redshift, the "index" is the frequency ratio, and `L_ν/ν³` constant is exactly
  `L'/n²` constant.
* **§7.A.2, the invariance of basic throughput.** `dΦ' = dA⊥ dΩ` is preserved
  along a beam. `geodesic.phase_space_volume()` returns 1.000000 for both
  symplectic and RK4 integrators, and `det J = 1` exactly when `M = 0`; those are
  throughput conservation measured on the map.

So the two invariants in `energy.py` and the one in `geodesic.py` are the same
pair of theorems, one holding along a *ray* and one along a *congruence*. The
practical consequence is the one `README` already draws: a fold is a point where
`dΦ'` collapses, so no amount of image-space filtering recovers it, and the fix
has to be in the sampling.

### 2.3 `p ∝ 1/|det J|` failed for the reason §2.5.2 predicts

Lab 04 tried importance sampling with the magnification and lost, and explained
it as a matter of measure. The thesis states the principle precisely:

> the best choice is to let `p(x) = c f(x)` ... This leads to an estimator with
> zero variance ... Unfortunately this technique is not practical, since we must
> already know the value of the desired integral in order to compute the
> normalization constant `c`. (§2.5.2)

Two corrections follow, and both sharpen lab 04 rather than contradict it.

**The right integrand for fold-finding is not `|det J|`, it is `δ(det J)`.**
"What is the density of folds on the screen?" is not `∫ |det J|` — that is the
image brightness, a different question. The fold-location density is a sum of
Dirac deltas on the finite set of zeros,

```
    ρ(θ)  =  Σ_k δ(θ − θ_k)  =  |∂_θ det J(θ)| · δ(det J(θ))
```

and it is that distribution, not the brightness, that lab 04 was trying to
importance-sample. Lab 04's `p ∝ 1/|det J|` is therefore importance sampling with
the wrong `f`: not merely a poor approximation to the ideal, but a density for a
different integral. It lands in the far field because `|det J|` is smallest
there, which is what lab 04 measured, and the measurement is right.

**`1/|det J|` is singular where `f = 0`, not where `f` is large.** In lab 04's
framing the singularity at the fold was supposed to be the reason it should work.
Under §2.5.2 it is the reason it cannot: the ideal density is proportional to the
integrand, and the fold integrand is `δ`, whose support is a point. Honest
importance sampling has to put mass there by construction — which, since the
lattice is closed form, means *enumerate* the deltas instead of sampling for
them. That is section 3.

---

## 3. §2.5.1, applied: the fold set is a closed form

`lab/lab05_veach.py` and `results/lab-05-veach.md` §1–3 measure this. The short
version: with `u = log(b/b_c − 1)` and Bozza's strong-deflection total turn
`ψ = −u + C`, `C = ln[216(7 − 4√3)] = 2.74136`, a fold is `sin ψ = 0`, so

```
    u_k  =  C − kπ        (k = 2, 3, 4, …)
```

which certifies at `k = 2, 3, 4` with two rays each, against `foldtree`'s 1425
rays for the same window, and which also answers lab 04's open question — the
`3.19` is `π` seen through a `dt = 0.125` kernel (`|dα/du|` measures `−0.999`
against DOP853, `−0.977` against the fixed-step kernel).

The thesis's lesson here is §2.5.1 ("the use of expected values"): replacing a
random quantity by its expected value is the preferred variance reduction
*whenever the expectation is cheap*, and Spanier & Gelbard's counterexample
notwithstanding, a closed form for the thing you are hunting is the strongest
possible form of it.

**What that costs us.** Lab 04's argument for the fold index was that `u` is the
analytic coordinate in which fold density is uniform. The lattice says the
coordinate is not just good, it is exact — so in Schwarzschild the index is
solving a problem the metric already solved. That does not invalidate it: the
index is the only tool that transfers to Kerr, where `C` and `ψ` do not exist.
It does mean the honest framing is "the index is what you use when the physics
stops being one-parameter", and the Schwarzschild numbers should be presented as
the calibration of the index, not as its application.

---

## 4. §5.A, §8.3.3, §8.3.4: the fold set is a delta-constrained surface

This is the deepest transfer in the thesis, and it is the one that reads as if it
were written about this repository.

**§8.3.3, "the limitations of local path sampling."** Veach defines local
sampling as: generate each vertex by sampling a distribution, then connect. He
then shows that the only paths a local sampler can produce are those containing
the substring `DD`, and that a path through a specular vertex — `DSD` and its
extensions (his Corollary 8.2) — cannot be generated at all, because the set of
positions that satisfy a specular constraint has **area measure zero**. The
"impossible paths" table (his Table 8.2) follows: caustics seen through a
specular chain, light through a pinhole, and so on.

**The fold set is that set.** `det J = 0` is one scalar constraint on a
one-parameter screen, so the fold set is codimension one and of measure zero in
the sampling measure. Any estimator built by drawing `b`'s and asking "is
`det J` small here?" is a local sampler aimed at a delta, and it must fail in
exactly the way Veach proves it must. That is a stronger statement than lab 04's
measurement, and it explains why the measured ratio was *exponential*
(`4.1e8` uniform-in-`b` rays against 41) rather than merely large: the cost of
hitting a codimension-one set by uniform sampling grows like `1/width`.

**§8.3.4, "approaches to non-local sampling."** Veach lists the ways out, and
this repository has already chosen one of them without noticing:

| his approach | here |
|---|---|
| constraint solving / direction from the structure | `foldtree.query`'s bisection: IVT on `det J` |
| manifold exploration: walk *along* the constraint set, re-using the path | the fold index's bracket reuse, and (`Kerr`) the natural next step |
| perturbation of a specular chain | `foldtree.refit`, which lab 04 measured as *not* cheaper in 1-D |

And §5.A is the toolkit for the "density on a measure-zero set" part: Dirac
distributions as linear functionals, with the change-of-variable identities that
make `δ(det J)` computable. Two practical consequences:

1. **Report the fold set as a set, not as a density.** `query` already returns
   zeros plus brackets plus a `width`; that is the right shape and the thesis is
   why.
2. **`sheet_labels` is a winding number, and winding number is path length.**
   See §5.3.

---

## 5. Chapter 9: what MIS is for, and what it is not for

### 5.1 It does not apply to fold finding

MIS estimates `∫ f dμ` by combining samples from several densities `p_i` with
weights `w_i`, subject to `Σ w_i = 1`. Fold finding is not that: it is root
finding, and the answer is a *set*, not a number. A MIS estimator would give an
estimate of an integral and an error bar; `query` gives exact brackets and a
completeness guarantee. There is nothing to improve.

### 5.2 It does apply to the pixel, and the bound is the interesting part

A pixel is `∫ f dμ` with `f = 2π L(ψ) sin ψ |dψ/db|`, and a lensed camera has the
glossy-highlight structure: sample the footprint, sample the sky, or sample the
source, and each wins somewhere. Veach's Theorem 9.2 says the balance heuristic
is within

```
    Var[MIS]  ≤  Var[best]  +  (1/min_i n_i − 1/Σ_i n_i) I²
```

of the best combination strategy *that exists*, which is a much stronger claim
than "close to the best of the techniques you have". `results/lab-05-veach.md`
§4 is that theorem instantiated on the closed-form map: the worst single
technique is `4.45σ`, the balance heuristic is `0.694σ`, and the cutoff heuristic
of §9.2.3 recovers the remaining gap when one technique is nearly proportional to
the integrand (`0.314 → 0.210` at `α = 0.1`).

### 5.3 The sheet index is the discrete choice, and §9.2.4 makes it optimal

Here is the part that needed the photon ring. To use the balance heuristic you
must evaluate **every** technique's density **at a sample drawn from another**:

> given a sample `X` generated using technique `p_i`, we also need to evaluate the
> probabilities `p_k(X)` with which all of the other `n − 1` techniques generate
> that sample point ... it is just a matter of reorganizing the routines that
> compute probabilities, and expressing all densities with respect to the same
> measure. (§9.2.2)

For a lensed camera, "sample the sky and push the sample forward" is not a
density on the screen at all: a sky direction has **infinitely many** preimages,
one per sheet, and the preimage density in screen coordinates is a sum

```
    p_sky(θ)  =  Σ_{n≥0}  |dψ_n/dθ| (θ)
```

whose terms grow with `n` — the `n`-th preimage sits at `b_n − b_c ∝ e^{−nπ}`
(measured: the lattice spacing is `π` in `u`, so `e^{−π} = 0.0432` per sheet), and
`|dψ/dθ| ∝ 1/(b_n − b_c) ∝ e^{+nπ}`. The sum diverges, because the map is a
covering map and a uniform sky density spreads over infinitely many sheets.

Veach's answer to exactly this situation is §9.2.4, the **one-sample model**: when
the choice of technique is *discrete*, the balance heuristic is not merely good
but **optimal** (Theorem 9.4, `Var[MIS] ≤ Var[F]` for any unbiased `F`). So the
correct estimator for a lensed camera picks a sheet `n` with probability `c_n`,
samples within that sheet, and weights by `c_n p_n/(Σ_k c_k p_k)` — and
`limence.sheets.sheet_labels` is precisely the label that makes `n` a random variable.

The cost of the choice is set by the same `e^{−π}`: truncating the sheet sum at
`n_max` leaves a relative error of about `e^{−π n_max}`, so `n_max = 5` puts it
below `10⁻⁷`. `1/π · ln 10⁶ = 4.4`. That is the only quantitative use this
repository has for the demagnification factor, and it is a real one: it says how
many `n`-ring images a renderer has to enumerate before the balance heuristic's
weights are accurate.

### 5.4 And on allocation, §9.4.2

Lab 04 spent 65 rays building the index and 18 bisecting. The thesis's §9.4.2
asks how to divide a fixed budget among techniques, and the classical answer —
`n_i ∝ sqrt(Var_i)` for independent techniques — is the right frame for
"coarse scan against bisection" too. It is not implemented, and it would be a
small, well-posed experiment: the variance of a bracket's width is known in
closed form (`width/2^m` after `m` bisections), so the allocation is analytic.

---

## 6. §2.7.2 and §10.4.1: the ray budget, which we set by hand

`ray_differential` runs to `lam_max = 2e5` with a step `dt` chosen by the caller,
and lab 04 found that at `dt = 0.5` the deepest fold is not misplaced but
*absent*: a near-critical ray lingers at `r = 3` for an affine time that diverges
like `log 1/(b − b_c)`, so no single step resolves both the infall and the
winding.

That is a textbook Russian-roulette problem with the sign flipped: it is
**splitting**. The thesis's §2.7.2 gives the unbiased machinery (continue with
probability `q`, weight by `1/q`) and §10.4.1 the efficiency-optimised version
(choose `q` from the estimated contribution). Here the "particle" is a ray
segment and the "contribution" is the phase accuracy of the swept angle, which
`lab/lab05_veach.py` measures directly: `|dα/du|` is `0.977` at `dt = 0.125`,
`0.999` at DOP853. So the cheapest correct fix for the deepest folds is a step
size tied to `r` (or to `|x × v| / r`), not more rays — and the measurement that
says so is in this lab, not in the sampler.

---

## 7. §3.7.3 and §4.6: the inverse problem needs the adjoint

`README` names the third ambition honestly:

> If the map is the object, you can *prescribe* it. Fix the magnification field
> you want, solve for the mass distribution that produces it: that is a
> Monge–Ampère problem.

Solving it by finite differences over mass distributions costs one transport per
column. The thesis's adjoint sections are the alternative: §3.7.3 introduces
importance transport as the adjoint of the light transport operator, §4.6
develops `K*` explicitly and shows that a measurement's derivative with respect
to a parameter can be obtained by transporting importance from the sensor rather
than by re-transporting radiance from every source. Applied here, the object that
is missing is not `det J` but its derivative with respect to the mass density —
a *second* variation of the geodesic flow — propagated alongside the first.

The repository has the forward machinery (`tangent._rhs` is a first variation
with the `δh` term) and the test that keeps it honest (finite differences). The
adjoint version would be the next real piece of maths, and it is the only route
to the Monge–Ampère problem that does not cost a transport per column of the
Jacobian.

---

## 8. Chapter 11: Metropolis, for Kerr

MLT's premise is that path space is high-dimensional and its structure is
expensive to rediscover per sample, so you walk it: propose a mutation, accept
with the Metropolis ratio, and keep the rest of the path.

The 1-D analogue here is exact and cheap, which is why MLT does not pay in
Schwarzschild: the fold set is a finite list of points, and bisection finds them
exactly. Two pieces of chapter 11 do transfer:

* **§11.4.4, lens subpath mutations.** Reuse a subpath across samples, stratify
  the reused part over the image plane, and note that *subpath reuse does not
  influence the acceptance probability*. That is `foldtree.instance` (reuse
  across mass, zero rays, bit-identical) and it is `refit` (same grid, new
  enclosures). Lab 04's finding that refit is not cheaper than rebuild is the
  MLT lesson in its correct form: reuse only pays where the reused part is
  expensive, and here every leaf *is* the expensive part.
* **§11.5, two-stage MLT.** Use the walk for the hard part and a deterministic
  method for the easy part. This is already the design: closed-form lattice where
  the strong-deflection limit holds, index where it does not.

For Kerr the trade flips, because the fold set becomes a curve `F(θx, θy) = 0` in
two parameters with no closed form. That is where a Metropolis walk along the
curve — propose a small step, accept if `|F|` does not grow — becomes the cheap
method, and where `foldtree`'s 2-D extension should look first.

---

## 9. What does not apply, and why

* **§5 non-symmetric scattering, §6 reciprocity.** Both are about BSDF's: how
  refraction and shading normals break the symmetry of the transport operator.
  There are no scattering surfaces in this problem. The nearest analogue is the
  redshift factor `g`: a frequency shift *is* a non-symmetric "scattering event",
  and `energy.py` already handles it correctly by using the invariant
  `I_ν/ν³` rather than pretending `g = 1`. Veach's machinery is not needed
  because the transport is through vacuum and the invariant is exact.
* **§10 bidirectional path tracing.** BDPT exists to connect light subpaths to
  sensor subpaths efficiently. Here light comes from infinity (or a disc) and
  the "sensor" is a pinhole, so every path is a single geodesic from the camera:
  there is nothing to connect. The one-sheet-per-path structure that BDPT
  exploits is what `sheets` already labels.
* **§1.4.4 unbiased vs consistent.** The fold index gives *certified* brackets,
  which is stronger than unbiasedness: a bracket either contains a zero or the
  run is incomplete, and `query` says which. Worth stating, because "unbiased"
  is often used in this literature as if it were the strongest available claim.

---

## 10. Three corrections to our own claims

Written down here rather than quietly fixed, in the same spirit as lab 04's
correction of the README's "extra images" column.

| claim | where | what is wrong | replacement |
|---|---|---|---|
| "the gaps are constant (`3.19 ± 0.03`), so the fold density per unit `b` grows like `1/(b − b_c)`" | `README`, `docs/ray-tracing-pipeline.md`, `results/lab-04-fold-index.md` | the spacing is `π = 3.1416`, not 3.19 | `u_k = C − kπ`, `C = ln[216(7−4√3)] = 2.74136`, certified by two rays at k = 2,3,4 (k = 5 at dt = 0.0625) |
| "the 1.5 % excess is not numerical error either" | `results/lab-04-fold-index.md` §1 | it is the fixed-step kernel: `dα/du = −0.977` at `dt = 0.125`, `−0.999` at DOP853 | the local slope is 0.999, so the spacing is π to 0.1 %; the kernel supplies the rest |
| "`p ∝ 1/|det J|` is the principled density" | `README`, `results/lab-04-fold-index.md` §2 | it is the principled density for *brightness*, not for folds | the fold density is `Σ δ(θ − θ_k)`; the closed form enumerates it (§3) |

None of these changes a number that lab 04 measured; they change what the numbers
mean.

---

## 11. If you want to implement one thing

In order of value per line of code:

1. **The lattice as a predictor.** ~20 lines in `foldtree`: `predict(k)` returning
   `C − kπ`, plus a certificate check. Replaces the coarse scan for `u < −4`,
   and it is the only part of the index that is *sound* without a completeness
   caveat.
2. **A step size that depends on `r`.** §6 above; the measurement that motivates
   it is in this lab, and the payoff is the deepest two folds.
3. **The one-sample estimator over sheets** (§5.3). It is the only piece of
   chapter 9 that is both rigorous and specific to a lensed camera, and the
   truncation constant `e^{−π}` is already measured.
4. **The adjoint second variation** (§7). The largest piece of maths on this list,
   and the only route to the inverse problem.

The 2-D fold index (§8) is the one to attempt only together with Kerr, because
without a second parameter there is nothing for it to index — a conclusion lab 04
already reached from the measurement side.

---

## Appendix: the five formulas worth copying

Kept here with their thesis equation numbers, because they are the parts that
would otherwise be retyped from memory, and got subtly wrong.

**1. The multi-sample estimator** (9.4). Any unbiased combination of several
techniques is a set of weighting functions:

```
    F  =  Σ_i  (1/n_i) Σ_j  w_i(X_ij) · f(X_ij) / p_i(X_ij),
    with   Σ_i w_i(x) = 1  wherever f(x) ≠ 0,
    and    w_i(x) = 0     wherever p_i(x) = 0.
```

The second condition is the one that bites in a lens: a technique that cannot
*reach* a point must not be given weight there, which is why the sheet sum in
§5.3 has to be truncated somewhere honest.

**2. The balance heuristic** (9.8), and the bound that makes it the default
(theorem 9.2, equation 9.9):

```
    w_i(x)  =  n_i p_i(x) / Σ_k n_k p_k(x)
    Var[balance]  ≤  Var[any other w]  +  (1/min_i n_i − 1/Σ_i n_i) · I²
```

**3. The cutoff heuristic** (§9.2.3.2). For low-variance problems, where one
technique dominates and the balance heuristic's gap is visible: drop any
technique whose density is below `α` times the maximum, then renormalise. `α` of
about 0.1 is what the thesis uses, and what `lab05_veach.py` measures.

**4. The one-sample estimator** (9.15), which is the right model whenever the
choice of technique is discrete — including the choice of sheet:

```
    F  =  w_I(X_I) · f(X_I) / (c_I p_I(X_I)),
    I ~ c,   X_I ~ p_I,
```

and for this model the balance heuristic is *optimal* (theorem 9.4): there is
nothing to tune.

**5. Russian roulette and splitting** (§2.7.2). Continue a path with probability
`q` and divide its weight by `q`; it stays unbiased for any `q`, and
§10.4.1's efficiency-optimised choice picks `q` from the estimated contribution.
The unit here is a ray segment, and the "contribution" is the phase accuracy of
the swept angle, which lab 05 measures.
