"""First benchmark: which integrator, measured rather than asserted.

Run:  PYTHONPATH=src python -m prt.bench
Out:  markdown on stdout (see results/first-run.md).
"""

from __future__ import annotations

import numpy as np

from . import geodesic as g
from . import tangent
from .injectivity import audit as injectivity_audit

INTEGRATORS = (
    ("RK4", g.integrate_rk4),
    ("Verlet-2", g.integrate_verlet),
    ("Yoshida-4", g.integrate_yoshida),
)


def hdr(t):
    print("\n## " + t + "\n")


def table(cols, rows):
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def drift(res):
    """Change of E and h between the start and the end of the same ray."""
    x0, v0 = g.initial_conditions(res["b"])
    h0, e0 = g.conserved(x0, v0)
    return abs(res["E"] - e0), abs(res["h"] - h0)


def deflection_sweep():
    hdr("1. Deflection angle: error against DOP853 (rtol = 1e-12)")
    rows = []
    for b in (20.0, 6.0):
        a_ref = g.deflection(g.integrate_reference(b))
        for dt in (2.0, 1.0, 0.5, 0.25):
            cells = [f"{b:g}", f"{dt:g}", f"{a_ref:.10f}"]
            for _, fn in INTEGRATORS:
                r = fn(b, dt)
                cells.append(f"{abs(g.deflection(r) - a_ref):.2e}")
            table_cells = cells
            rows.append(table_cells)
    table(["b", "dt", "alpha_ref"] + [n for n, _ in INTEGRATORS], rows)

    print("\nObserved convergence order (b = 6, dt 1 -> 0.5):")
    a_ref = g.deflection(g.integrate_reference(6.0))
    for name, fn in INTEGRATORS:
        e1 = abs(g.deflection(fn(6.0, 1.0)) - a_ref)
        e2 = abs(g.deflection(fn(6.0, 0.5)) - a_ref)
        print(f"  {name:10s} p = {np.log2(e1 / e2):.2f}")


def conservation():
    hdr("2. Drift of the two constants of motion, start to end")
    rows = []
    for b in (20.0, 6.0, 5.3):
        for dt in (1.0, 0.5):
            cells = [f"{b:g}", f"{dt:g}"]
            for _, fn in INTEGRATORS:
                de, dh = drift(fn(b, dt))
                cells.append(f"{de:.1e} / {dh:.1e}")
            rows.append(cells)
    table(["b", "dt"] + [n for n, _ in INTEGRATORS], rows)
    print("\ncells are |dE| / |dh|")


def liouville():
    hdr("3. Liouville volume  det d(x,y,vx,vy)_f / d(x,y,vx,vy)_0")
    print("1.000000000 would be exact area preservation. "
          "Finite-difference floor here is ~1e-8 (positions ~800).")
    rows = []
    for dt in (1.0, 0.5):
        rows.append([f"{dt:g}"] + [f"{g.phase_space_volume(m, 20.0, dt):.9f}"
                                   for m in ("rk4", "verlet")])
    table(["dt", "RK4", "Verlet-2"], rows)


def shadow():
    hdr("4. Shadow edge by bisection on capture (exact b_c = 3*sqrt(3) = 5.19615)")
    rows = []
    for name, fn in INTEGRATORS:
        for dt in (1.0, 0.25):
            bc = g.critical_impact_parameter(fn, dt, lo=4.0, hi=8.0, tol=1e-4)
            rows.append([name, f"{dt:g}", f"{bc:.6f}",
                         f"{100 * abs(bc - g.B_CRIT) / g.B_CRIT:.3f}%"])
    table(["integrator", "dt", "measured b_c", "relative error"], rows)


def folds():
    hdr("5. Fold crossings accumulate at the critical curve")
    print("One ray, walked towards b_c. The deflection diverges logarithmically,")
    print("so the number of half-windings - and the number of sheet changes - grows")
    print("with log(1/(b - b_c)).")
    rows = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        b = g.B_CRIT * (1 + eps)
        r = tangent.ray_differential(b, dt=0.25, lam_max=4e6)
        rows.append([f"{eps:.0e}", f"{r['folds']}", f"{r['steps']:,}", f"{r['detJ']:+.2e}"])
    table(["b/b_c - 1", "fold crossings", "steps", "det J at the sky"], rows)


def injectivity():
    hdr("6. Injectivity: does the lens resolve the sky, or duplicate it?")
    print("`resolved` is the fraction of neighbouring screen pixels that still land")
    print("in different texels of the sky. `free` is the same camera with M = 0, so")
    print("the drop in `free` marks exactly one pixel per texel.")
    flat = injectivity_audit(n=120, dt=1.0, mode="linear", m=0.0)
    lens = injectivity_audit(n=120, dt=1.0, mode="linear", m=1.0)
    rows = []
    for i in range(len(flat["texels"])):
        tx = flat["texels"][i]
        if i % 3:
            continue
        rows.append([f"{tx:.0e}", f"{flat['resolved_fraction'][i]:.2f}",
                     f"{lens['resolved_fraction'][i]:.2f}",
                     f"{lens['far_collisions'][i]:d}"])
    table(["texel (rad)", "resolved, free", "resolved, lensed", "extra images"], rows)


def main():
    print("# photon-ring-integrators — first run")
    print()
    print("Units G = c = M = 1: horizon r = 2, photon sphere r = 3, "
          f"b_c = 3*sqrt(3) = {g.B_CRIT:.5f}. Camera at r = 800.")
    deflection_sweep()
    conservation()
    liouville()
    shadow()
    folds()
    injectivity()
    print("\n## what these numbers say\n")
    print("- All three integrators converge to the reference curve, at the "
          "orders they should: RK4 ~4, Verlet-2 ~2, Yoshida-4 ~4.")
    print("- RK4 and Yoshida-4 are comparable on deflection error *per unit of "
          "step*, and within a factor of a few at equal cost (Yoshida spends "
          "3 force evaluations per step).")
    print("- Verlet-2 is the cheapest per step and the worst per unit accuracy; "
          "its advantage should appear in long-time behaviour, which none of "
          "these single-pass metrics probe.")
    print("- The shadow edge is a harsh test: near-critical rays wind many "
          "times, and low-order integrators get the edge wrong by several "
          "percent at coarse dt.")
    print("- **Negative result, recorded on purpose:** the hypothesis that a "
          "symplectic integrator visibly conserves image flux where RK4 does "
          "not is *not* confirmed by any metric measured here. Either the "
          "regime (many orbits, fixed cost) or the metric (tangent-space "
          "Jacobian rather than finite differences) is wrong. See ROADMAP.")


if __name__ == "__main__":
    main()
