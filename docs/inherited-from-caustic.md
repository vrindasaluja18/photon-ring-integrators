# What we borrowed from `teerthsharma/caustic`, and what we did not

`teerthsharma/caustic` is a dynamical-systems programme applied to a transformer's
token-to-token transport map. This note records the transfer, because the
architecture of the argument is close enough to be useful and different enough
that a careless transfer would be wrong.

## Their object

Not a point cloud of hidden states. The module docstring in `caustic/jacobian.py`
is explicit about why:

> A point cloud is an observable of the past [...]. `J_l(t)` is the operator that
> carries a perturbation forward, so it is causal by construction. That is the
> whole reason for working in Jacobian space rather than state space.

From there: the Jacobian product along a trajectory (`cocycle.py`), Benettin QR
re-orthonormalisation to keep all directions alive (`lyapunov_spectrum`), the
Oseledets filtration encoded as `(birth, death, multiplicity)` bars so that
persistence tooling applies unchanged (`oseledets.py`), and the detection
mechanism stated as **non-injectivity**, not as a singularity.

## The correction we took from them

`caustic/experiments/fold_collision.py` contains the sentence that changed our
week-2 plan:

> `sigma_max`, `log_volume` and `tail_alpha` are crease detectors: they respond to
> the map becoming singular, `det J -> 0`. But the mechanism under test does not
> require a singularity. [...] Local invertibility everywhere does not imply
> global injectivity. [...] Looking for hallucination at `det J -> 0` is looking
> in the wrong place.

For a camera near a black hole the same distinction splits in two:

| phenomenon | mathematics | `det J` |
|---|---|---|
| critical curve / shadow edge, `b = b_c` | fold (crease) | `-> 0`, changes sign |
| photon ring, images with winding n = 0, 1, 2, ... | covering map, many sheets | finite and well conditioned |

So the ring is **not** an infinite stack of folds. It is one well-behaved map with
infinitely many sheets, and the crease is only at `b_c`. Any detector built on
`det J -> 0` would see the shadow edge and miss the ring entirely. Our earlier
roadmap said the opposite; it is corrected here.

## Dictionary

| `caustic` | this repository |
|---|---|
| transport map `h_l -> h_{l+1}` at one token | null geodesic flow, one ray |
| Jacobian `J_l(t)` of the layer map | differential of the geodesic map, `d x_hit / d x_pixel` |
| cocycle `J_n ... J_1` along a token sequence | tangent propagator along affine parameter lambda |
| Benettin QR, `log|R_ii|` accumulated | same algorithm; replaces our finite-difference Jacobian |
| direction death (`log|R_ii| -> -690`) | ray crossing a fold: `det J -> 0`, sign flip |
| Oseledets filtration as persistence bars | sheet stratification of the image by winding number |
| injectivity audit: do distinct entities collide? | do distinct source texels collide in the lensed image? |
| contrast / paraphrase controls | must-not-collide / should-collide ray pairs |
| derived structure becomes the data structure (guard, governor, repair) | (det J, sheet index, fold flag) becomes the image representation |

## What we borrow

1. **Jacobian-first, not state-first.** The observable worth carrying is the
   derivative of the map, because it is what transports a perturbation forward.
   This is the same claim as `det J = 1/mu_lens` and it is better argued in their
   docstring than in ours.
2. **Benettin QR instead of finite differences.** Our `phase_space_volume()` hits
   a `1e-8` finite-difference noise floor at `r ~ 800`; QR of the tangent map does
   not. It also keeps every direction separated over thousands of steps, which is
   exactly the near-critical regime.
3. **The collision audit, with controls.** "Do two distinct inputs land on the
   same output?" is measurable with no ground truth. For rendering it becomes an
   *information* metric: how many distinct source texels survive the lens? That is
   a quantity GRRT codes do not report.
4. **Marking a degeneracy instead of averaging it.** A clamped `log|R_ii|` that
   reads "this direction died" is better than a NaN that poisons a mean, and it is
   the natural place to attach a sheet index.

## What does not transfer

* **The map.** Theirs is a learned, discrete, non-smooth map with no metric and no
  conserved quantities. Ours is a smooth Hamiltonian flow on a Lorentzian manifold
  with exact `E`, `L` and (in Kerr) `Q`.
* **The status of the exponents.** They state plainly that Oseledets' hypotheses
  (invariant measure, cocycle identity, integrability, a limit) are not
  established, and that calling their numbers Lyapunov exponents would be "wrong,
  not merely unproven". For a null congruence the analogous object is exact: the
  Jacobian obeys the geodesic deviation equation, its log-derivative is the
  expansion `theta`, and `d(det J)/dlambda = theta det J`; Raychaudhuri's equation
  then *predicts* the crease at finite affine parameter instead of detecting it.
  We are one level up in rigour and should behave like it.
* **The numbers.** 0.995 AUROC and five proved bounds are results about language
  models. Nothing about them transfers to a ray tracer, and quoting them here
  would be dishonest.

## Consequence for the roadmap

Week 2 becomes: tangent propagator by QR (not finite differences), emit
`(det J, sheet index, fold flag)` per ray, and report an injectivity audit of the
lensed image with must-not-collide and should-collide controls.

Upstream: <https://github.com/teerthsharma/caustic>
