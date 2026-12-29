# photon-ring-integrators

**Does a symplectic integrator preserve image flux better than RK4?**

A conservation audit for general-relativistic ray tracing. Week 1: three integrators, a
reference solution, eleven tests, and one honest negative result.

Units `G = c = M = 1`: horizon `r = 2`, photon sphere `r = 3`, shadow edge
`b_c = 3*sqrt(3) = 5.19615`.

## The question

A renderer near a black hole integrates null geodesics. Every GRRT code does this with a
high-order adaptive Runge-Kutta, even though the system is Hamiltonian and symplectic
integrators exist that conserve its structure *exactly*.

The folklore claim this repo exists to test:

> higher-order methods are more accurate, but they leak phase-space volume, so the photon
> ring's brightness profile is biased, while a symplectic method keeps the flux right even
> when the trajectory is worse.

If true that is a rendering result, not a physics result: flux is an *area* (etendue,
`det d x_hit / d x_pixel`), and area is what a symplectic map preserves.

**Week 1 says: not so fast.**

## What is here

```
src/prt/geodesic.py   null geodesics, four ways
                        integrate_reference  DOP853 rtol=1e-12   ground truth
                        integrate_rk4        classic RK4           not symplectic
                        integrate_verlet     velocity Verlet       symplectic O(dt^2)
                        integrate_yoshida    triple-jump Verlet    symplectic O(dt^4)
                      plus critical_impact_parameter() and phase_space_volume()
src/prt/bench.py      the four benchmark tables
tests/                11 physics assertions
results/first-run.md  unedited output of the benchmark
```

The geodesic equation is used in Cartesian form, exactly equivalent to `u'' + u = 3M u^2`
and free of coordinate singularities:

```
x'' = -3 M h^2 x / r^5 ,     h = |x cross v|        conserved
E^2  = |v|^2 - 2 M h^2 / r^3                       conserved
```

Both conserved quantities are computed, never assumed, so drift is measured rather than
hidden.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m prt.bench
python -m pytest -q
```

## First results

Full output: `results/first-run.md`.

Convergence, deflection angle at `b = 6M` against DOP853:

| integrator | observed order |
|---|---|
| RK4 | 4.16 |
| Verlet | 1.92 |
| Yoshida (4th-order symplectic) | 3.87 |

Conservation, `|dE| / |dh|` from start to end of one ray:

| b | dt | RK4 | Verlet | Yoshida |
|---|---|---|---|---|
| 20 | 1.0 | 7.2e-10 / 4.7e-09 | 3.7e-15 / 8.5e-14 | 1.0e-14 / 2.8e-14 |
| 6 | 1.0 | 4.7e-05 / 1.5e-04 | 2.2e-15 / 6.4e-14 | 4.4e-15 / 6.5e-13 |
| 5.3 | 1.0 | 1.1e-03 / 2.8e-03 | 1.0e-13 / 3.9e-13 | 2.9e-13 / 2.2e-13 |

The symplectic pair holds `E` at roundoff. RK4 loses three to thirteen digits, the closer
the ray gets to the photon sphere.

Shadow edge by bisection on capture (exact 5.19615):

| integrator | dt = 1 | dt = 0.25 |
|---|---|---|
| RK4 | 0.007 % | 0.000 % |
| Verlet | 18.6 % | 0.263 % |
| Yoshida | 7.9 % | 0.009 % |

## The result that matters so far

The columns disagree in an interesting way:

* **conservation**: symplectic wins by about ten orders of magnitude, at any step size;
* **geometry**: RK4 wins at the same step size, and gets the shadow edge right where
  second-order Verlet is 19 percent off;
* **Liouville volume** (det of the 4x4 phase-space Jacobian): indistinguishable at the
  finite-difference floor, so this metric does not separate them at all.

So "symplectic conserves what matters for images" is **not** demonstrated. What is
demonstrated is that the standard metrics disagree, and that any claim of a rendering
advantage has to name the observable. That is the week-1 outcome, recorded rather than
buried.

## Roadmap

| week | question | deliverable |
|---|---|---|
| 2 | does the tangent-space Jacobian (variational equations, not finite differences) separate the integrators? | `det J` as a first-class output, `mip = 0.5 log2 det` |
| 3 | near-critical regime at fixed cost: the n=1 / n=2 ring brightness ratio | a bias measurement per integrator, with cost axes |
| 4 | can the error be certified rather than measured? interval arithmetic through the integrator | per-pixel error bars on a lensed image |
| - | Kerr: Carter constant, frame dragging, integrable quadratures | Schwarzschild-only code becomes Kerr-capable |

Traps, recorded so they are not rediscovered:

* finite differences at `r ~ 800` have a noise floor near `1e-8`; the symplectic volume
  defect is smaller than that, so it cannot be seen this way. Use the variational
  equations;
* Verlet holds `h` fixed by construction, so its `|dh|` column flatters it. `E` is the
  honest test;
* `b -> b_c` needs unbounded affine length; any fixed `lam_max` silently truncates rays.

## Why it might matter

If flux is the thing worth conserving, the right integrator depends on the observable:
photon-ring brightness ratios (flux), shadow size (geometry), lensed backgrounds
(footprint). Rendering needs all three at once and nobody has published which integrator
is right for which.

## References

* Gralla and Lupsasca, The Null Geodesics of the Kerr Exterior, https://arxiv.org/abs/1910.12881
* Cunha and Herdeiro, Shadows and strong gravitational lensing: a brief review, https://arxiv.org/abs/1801.00860
* James et al., Gravitational Lensing by Spinning Black Holes ... and in the Movie Interstellar, https://arxiv.org/abs/1502.03808
* FANTASY, symplectic geodesic integrator for arbitrary metrics, https://arxiv.org/abs/2010.02237
* GRRT codes to audit: GRay https://arxiv.org/abs/1303.5057, RAPTOR I https://arxiv.org/abs/1801.10452, RAPTOR II https://arxiv.org/abs/2007.03045, Odyssey https://arxiv.org/abs/1601.02063, GYOTO 2.0 https://arxiv.org/abs/2311.18802
* Igehy, Tracing Ray Differentials, https://graphics.stanford.edu/papers/trd/

## License

MIT.
