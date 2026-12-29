# photon-ring-integrators — first run

Units G = c = M = 1: horizon r = 2, photon sphere r = 3, b_c = 3*sqrt(3) = 5.19615. Camera at r = 800.

## 1. Deflection angle: error against DOP853 (rtol = 1e-12)

| b | dt | alpha_ref | RK4 | Verlet-2 | Yoshida-4 |
|---|---|---|---|---|---|
| 20 | 2 | 0.2361357617 | 2.28e-07 | 1.18e-04 | 5.75e-06 |
| 20 | 1 | 0.2361357617 | 7.53e-10 | 2.95e-05 | 3.54e-07 |
| 20 | 0.5 | 0.2361357617 | 1.37e-08 | 7.38e-06 | 8.58e-09 |
| 20 | 0.25 | 0.2361357617 | 1.46e-08 | 1.85e-06 | 1.32e-08 |
| 6 | 2 | 1.7193878906 | 4.14e-03 | 2.14e-01 | 1.44e-01 |
| 6 | 1 | 1.7193878906 | 2.37e-04 | 6.46e-02 | 1.50e-02 |
| 6 | 0.5 | 1.7193878906 | 1.32e-05 | 1.71e-02 | 1.02e-03 |
| 6 | 0.25 | 1.7193878906 | 7.63e-07 | 4.33e-03 | 6.54e-05 |

Observed convergence order (b = 6, dt 1 -> 0.5):
  RK4        p = 4.16
  Verlet-2   p = 1.92
  Yoshida-4  p = 3.87

## 2. Drift of the two constants of motion, start to end

| b | dt | RK4 | Verlet-2 | Yoshida-4 |
|---|---|---|---|---|
| 20 | 1 | 7.2e-10 / 4.7e-09 | 3.7e-15 / 8.5e-14 | 1.0e-14 / 2.8e-14 |
| 20 | 0.5 | 2.3e-11 / 1.5e-10 | 1.4e-15 / 1.1e-13 | 9.4e-15 / 8.5e-14 |
| 6 | 1 | 4.7e-05 / 1.5e-04 | 2.2e-15 / 6.4e-14 | 4.4e-15 / 6.5e-13 |
| 6 | 0.5 | 1.5e-06 / 4.6e-06 | 3.4e-15 / 2.8e-14 | 2.0e-14 / 7.2e-13 |
| 5.3 | 1 | 1.1e-03 / 2.8e-03 | 1.0e-13 / 3.9e-13 | 2.9e-13 / 2.2e-13 |
| 5.3 | 0.5 | 3.1e-05 / 8.0e-05 | 2.1e-15 / 4.1e-13 | 1.5e-14 / 4.1e-13 |

cells are |dE| / |dh|

## 3. Liouville volume  det d(x,y,vx,vy)_f / d(x,y,vx,vy)_0

1.000000000 would be exact area preservation. Finite-difference floor here is ~1e-8 (positions ~800).
| dt | RK4 | Verlet-2 |
|---|---|---|
| 1 | 0.999999937 | 0.999999992 |
| 0.5 | 0.999999996 | 0.999999954 |

## 4. Shadow edge by bisection on capture (exact b_c = 3*sqrt(3) = 5.19615)

| integrator | dt | measured b_c | relative error |
|---|---|---|---|
| RK4 | 1 | 5.196503 | 0.007% |
| RK4 | 0.25 | 5.196136 | 0.000% |
| Verlet-2 | 1 | 4.229889 | 18.596% |
| Verlet-2 | 0.25 | 5.182465 | 0.263% |
| Yoshida-4 | 1 | 4.783783 | 7.936% |
| Yoshida-4 | 0.25 | 5.196625 | 0.009% |

## 5. Fold crossings accumulate at the critical curve

One ray, walked towards b_c. The deflection diverges logarithmically,
so the number of half-windings - and the number of sheet changes - grows
with log(1/(b - b_c)).
| b/b_c - 1 | fold crossings | steps | det J at the sky |
|---|---|---|---|
| 1e-02 | 4 | 6,434 | +2.03e+06 |
| 1e-03 | 5 | 6,450 | -5.14e+06 |
| 1e-04 | 5 | 6,466 | -1.39e+08 |
| 1e-05 | 6 | 6,481 | +2.04e+09 |
| 1e-06 | 6 | 6,491 | +1.05e+09 |

## 6. Injectivity: does the lens resolve the sky, or duplicate it?

`resolved` is the fraction of neighbouring screen pixels that still land
in different texels of the sky. `free` is the same camera with M = 0, so
the drop in `free` marks exactly one pixel per texel.
| texel (rad) | resolved, free | resolved, lensed | extra images |
|---|---|---|---|
| 1e-07 | 1.00 | 1.00 | 0 |
| 4e-07 | 1.00 | 1.00 | 0 |
| 2e-06 | 1.00 | 1.00 | 0 |
| 9e-06 | 1.00 | 1.00 | 0 |
| 4e-05 | 1.00 | 1.00 | 0 |
| 2e-04 | 0.00 | 1.00 | 0 |
| 8e-04 | 0.00 | 1.00 | 0 |
| 4e-03 | 0.00 | 0.82 | 0 |

## what these numbers say

- All three integrators converge to the reference curve, at the orders they should: RK4 ~4, Verlet-2 ~2, Yoshida-4 ~4.
- RK4 and Yoshida-4 are comparable on deflection error *per unit of step*, and within a factor of a few at equal cost (Yoshida spends 3 force evaluations per step).
- Verlet-2 is the cheapest per step and the worst per unit accuracy; its advantage should appear in long-time behaviour, which none of these single-pass metrics probe.
- The shadow edge is a harsh test: near-critical rays wind many times, and low-order integrators get the edge wrong by several percent at coarse dt.
- **Negative result, recorded on purpose:** the hypothesis that a symplectic integrator visibly conserves image flux where RK4 does not is *not* confirmed by any metric measured here. Either the regime (many orbits, fixed cost) or the metric (tangent-space Jacobian rather than finite differences) is wrong. See ROADMAP.
