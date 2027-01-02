"""Lab 04 - the fold is a thin target, and three ways to aim at it.

Four questions, four measurements:

  1 where are the folds                     det J = 0 in u = log(b/b_c - 1)
  2 what does a screen grid find            uniform in b vs uniform in u vs
                                            importance vs the fold index
  3 what does the index cost                build / refit / instance / query
  4 are collisions on the same sheet        the injectivity audit, labelled

Run:  python lab/lab04_fold_index.py       (~6 min)
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import foldtree as ft  # noqa: E402
from limence import geodesic as g  # noqa: E402
from limence import injectivity as inj  # noqa: E402
from limence import tangent as tan  # noqa: E402

DATA = ROOT / "results" / "lab04"
FIGS = ROOT / "results" / "figures"
for d in (DATA, FIGS):
    d.mkdir(parents=True, exist_ok=True)

INK, AMBER, TEAL, GREY, RULE = "#1b1b1b", "#b5761f", "#2c6f86", "#8a8a8a", "#d8d2c6"
D = 800.0
DT = 0.5
U_LO = -12.0     # the sampler comparison; deeper folds need dt <= 0.125
U_HI = ft.U_HI
RNG = np.random.default_rng(20260101)

plt = None


def style():
    global plt
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt_

    plt = plt_
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": RULE,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": GREY,
        "ytick.color": GREY, "font.size": 9, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
    })


def write_csv(name, header, rows):
    path = DATA / name
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path.relative_to(ROOT)}")


def sign_changes(u, detJ):
    """Zero brackets found by a sample set: consecutive samples that disagree."""
    s = np.sign(detJ)
    i = np.flatnonzero(s[:-1] * s[1:] < 0.0)
    return np.array([0.5 * (u[k] + u[k + 1]) for k in i])


# ---------------------------------------------------------------- 1. the folds
def experiment_folds():
    print("[1] where the folds are")
    rows = []
    t0 = time.perf_counter()
    tree = ft.build(u_lo=-18.0, u_hi=U_HI, n=4096, dt=DT, D=D)
    build_s = time.perf_counter() - t0
    q = ft.query(tree, tol=1e-4)
    print(f"  4096-ray scan in {build_s:.0f}s, {q['brackets']} brackets, "
          f"bisected with {q['traced']} more rays")
    zeros = q["zeros_u"]
    for k, z in enumerate(zeros):
        gap = (zeros[k + 1] - z) if k + 1 < len(zeros) else float("nan")
        rows.append([k, f"{z:.6f}", f"{ft.b_of_u(z, 1.0):.9f}", f"{gap:.4f}"])
        print(f"   fold {k}: u = {z:+9.5f}  b = {ft.b_of_u(z, 1.0):.9f}  "
              f"gap to next = {gap:.4f}")
    write_csv("folds.csv", ["fold", "u", "b", "gap_to_next_u"], rows)

    # the deepest fold needs a finer step than the others: the integrator, not the
    # sampler, is what limits the fold count at the critical curve
    check = []
    for dt in (0.5, 0.25, 0.125):
        tt = ft.build(u_lo=-18.0, u_hi=U_HI, n=256, dt=dt, D=D)
        zz = ft.query(tt, tol=1e-4)["zeros_u"]
        check.append([dt, 256, len(zz), " ".join(f"{z:.5f}" for z in zz)])
        print(f"  dt={dt}: {len(zz)} folds at {np.round(zz, 5)}")
    write_csv("dt_check.csv", ["dt", "rays", "folds", "u_positions"], check)
    return tree, zeros


# ------------------------------------------------------------- 2. the samplers
def _spacing(z):
    return np.mean(np.diff(np.sort(z))) if len(z) > 1 else float("nan")


def experiment_samplers(zeros):
    print("[2] what a screen grid finds")
    rows = []

    def measure(name, u_samples, extra=0, note=""):
        u_samples = np.sort(np.atleast_1d(u_samples))
        r = ft.trace(u_samples, dt=DT, D=D)
        found = sign_changes(u_samples, r["detJ"])
        hit = 0 if len(zeros) == 0 else np.min(np.abs(u_samples[:, None] - zeros[None, :]), axis=1)
        # a bracket is a claim that a fold is inside it; its width is the resolution
        # of that claim. Score each true fold by the width of the bracket holding it.
        idx = np.flatnonzero(np.sign(r["detJ"])[:-1] * np.sign(r["detJ"])[1:] < 0)
        is_bracket = np.zeros(max(len(u_samples) - 1, 0), dtype=bool)
        is_bracket[idx] = True
        widths = []
        for z in zeros:
            k = int(np.searchsorted(u_samples, z)) - 1
            if 0 <= k < is_bracket.size and is_bracket[k]:
                widths.append(float(u_samples[k + 1] - u_samples[k]))
            else:
                widths.append(np.inf)
        widths = np.array(widths)
        resolved = int(np.sum(widths < 0.5))
        finite = widths[np.isfinite(widths)]
        med = float(np.median(finite)) if finite.size else np.inf
        rows.append([name, len(u_samples) + extra, len(found), resolved,
                     f"{med:.4f}" if np.isfinite(med) else "inf",
                     f"{np.median(hit):.4f}", note])
        print(f"  {name:<22} rays={len(u_samples)+extra:<7} folds={len(found)}  "
              f"resolved={resolved}  median bracket {med:8.3f}  "
              f"median |u - fold| {np.median(hit):.3f}")
        return found

    for n in (64, 256, 1024, 4096):
        # a) uniform in b: the screen a renderer would actually sample
        b = np.linspace(ft.b_of_u(U_LO), ft.b_of_u(U_HI), n)
        measure(f"uniform in b, n={n}", ft.u_of_b(b))
        # b) uniform in u: the same budget, the coordinate the asymptote gives
        measure(f"uniform in u, n={n}", np.linspace(U_LO, U_HI, n))

    # c) importance sampling of the magnitude: two passes, the second reusing the
    #    first as a density estimate (a reservoir, in ReSTIR's terms)
    n0 = 256
    u0 = np.linspace(U_LO, U_HI, n0)
    d0 = ft.trace(u0, dt=DT, D=D)["detJ"]
    for power in (0.5, 1.0):
        cell = 0.5 * (np.abs(d0[:-1]) + np.abs(d0[1:])) ** (-power)
        cell = np.where(np.isfinite(cell), cell, 0.0)
        p = cell / cell.sum()
        k = RNG.choice(cell.size, size=4096, p=p)
        u1 = u0[k] + RNG.random(k.size) * np.diff(u0)[k]
        measure(f"importance p~1/|detJ|^{power}", np.concatenate([u0, u1]),
                note="two passes, second from a 256-ray reservoir")

    # d) the fold index: a coarse grid, then bisection only where the sign changes
    for n in (16, 32, 64):
        t0 = time.perf_counter()
        tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=n, dt=DT, D=D)
        q = ft.query(tree, tol=1e-3)
        n_rays = n + 1 + q["traced"]
        rows.append([f"fold index, n={n}", n_rays, q["brackets"], q["brackets"],
                     f"{q['width']:.2e}", f"{q['width'] / 2:.4f}",
                     f"query {time.perf_counter()-t0:.1f}s"])
        print(f"  fold index n={n:<4} rays={n_rays:<7} folds={q['brackets']}  "
              f"half-width {q['width']/2:.1e} in u")

    # what the two extremes would need for the same answer, from the resolution
    span = U_HI - U_LO
    tight = 1e-3
    lo_b = ft.b_of_u(U_LO)
    need_b = span / ((lo_b - g.B_CRIT) * tight)
    need_u = span / tight
    need_adaptive = 3 * np.log2(span / tight)
    print(f"  to place every fold to |du| <= {tight:g}:")
    print(f"    uniform in b      {need_b:,.0f} rays")
    print(f"    uniform in u      {need_u:,.0f} rays")
    print(f"    fold index        {need_adaptive:,.0f} rays")
    rows.append(["budget for |du|<=1e-3, uniform in b", int(need_b), len(zeros), len(zeros), "1e-3", "", "computed"])
    rows.append(["budget for |du|<=1e-3, uniform in u", int(need_u), len(zeros), len(zeros), "1e-3", "", "computed"])
    rows.append(["budget for |du|<=1e-3, fold index", int(need_adaptive), len(zeros), len(zeros), "1e-3", "", "computed"])
    write_csv("samplers.csv",
              ["strategy", "rays", "brackets", "resolved", "median_bracket_u",
               "median_gap_u", "note"], rows)
    return rows


# ---------------------------------------------------------------- 3. the index
def experiment_index():
    print("[3] what the index costs")
    rows = []

    t0 = time.perf_counter()
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=64, dt=DT, D=D)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    refit = ft.refit(tree)
    t_refit = time.perf_counter() - t0
    t0 = time.perf_counter()
    inst = ft.instance(tree, m=2.0)
    t_inst = time.perf_counter() - t0
    t0 = time.perf_counter()
    q = ft.query(tree, tol=1e-4)
    t_query = time.perf_counter() - t0
    rows.append(["build", 65, f"{t_build:.2f}", "traces the grid, derives enclosures"])
    rows.append(["refit", 65, f"{t_refit:.2f}", "same rays: in 1-D a refit re-traces every leaf"])
    rows.append(["instance (m=2)", 0, f"{t_inst*1e3:.2f}", "milliseconds: no rays at all"])
    rows.append(["query to 1e-4", q["traced"], f"{t_query:.2f}", "bisection, lockstep over brackets"])
    for r in ft.sweep(tree):
        rows.append([f"traversal level {r['level']}", r["nodes"],
                     f"{100.0*r['pruned']/max(r['nodes'],1):.1f}% pruned", "enclosure excludes 0"])
        print(f"  level {r['level']}: {r['nodes']:>3} nodes, {r['pruned']:>3} pruned "
              f"({100.0*r['pruned']/max(r['nodes'],1):.0f}%)")

    # mass invariance: the index built at m=1 answers for m=2 with no rays. The
    # claim is exact, so the check is exact: the same u grid, traced twice.
    u = np.linspace(-12.0, -2.0, 33)
    d1 = ft.trace(u, dt=DT, D=D, m=1.0)["detJ"]
    d2 = ft.trace(u, dt=DT * 2.0, D=D * 2.0, m=2.0)["detJ"]   # dt and D scale with m
    d3 = ft.trace(u, dt=DT, D=D, m=2.0)["detJ"]               # they do not
    rel_scaled = float(np.max(np.abs(d2 - d1) / np.abs(d1)))
    rel_raw = float(np.max(np.abs(d3 - d1) / np.abs(d1)))
    print(f"  mass instancing: max rel diff {rel_scaled:.2e} with dt scaled by m, "
          f"{rel_raw:.2e} without")
    rows.append(["mass instancing, dt scaled by m", 0, f"{rel_scaled:.2e}", "exact symmetry"])
    rows.append(["mass instancing, dt fixed", 0, f"{rel_raw:.2e}", "integrator error only"])

    # the camera distance does NOT instance: measure what it costs to move D
    for dd in (120.0, 3200.0):
        zz = ft.query(ft.build(u_lo=U_LO, u_hi=U_HI, n=256, dt=DT, D=dd), tol=1e-3)["zeros_u"]
        rows.append([f"camera at D={dd:g}", 257, len(zz), "folds move: D is not a scale symmetry"])
        print(f"  D={dd:g}: {len(zz)} folds at {np.round(zz, 3)}")
    write_csv("index.csv", ["operation", "rays", "cost_or_result", "note"], rows)


# --------------------------------------------------------------- 4. the sheets
def experiment_sheets(zeros):
    print("[4] are collisions on the same sheet")
    from scipy.spatial import cKDTree

    n = 160
    r = inj.audit(n=n, dt=DT, mode="linear", D=D)
    bs, dirs, screen = r["bs"], r["dirs"], r["screen"]
    det = tan.ray_differential_many(bs, dt=DT, D=D)["detJ"]
    # sheet index: how many image folds lie between this ray and the outside
    sheet = np.searchsorted(np.sort(zeros), ft.u_of_b(bs), side="left")
    rows = []
    for tx in (1e-4, 2e-4, 4e-4, 8e-4, 2e-3, 4e-3):
        pairs = sorted(cKDTree(dirs).query_pairs(r=2.0 * np.sin(0.5 * tx)))
        adj = [(i, j) for i, j in pairs if abs(i - j) == 1]
        far = [(i, j) for i, j in pairs if abs(i - j) > 1]
        far_same = sum(1 for i, j in far if sheet[i] == sheet[j])
        far_diff = len(far) - far_same
        adj_same = sum(1 for i, j in adj if sheet[i] == sheet[j])
        adj_diff = len(adj) - adj_same
        rows.append([f"{tx:.0e}", len(adj), adj_same, adj_diff, len(far), far_same, far_diff])
        print(f"  texel {tx:.0e}: adjacent {len(adj):>3} (same sheet {adj_same:>3}, "
              f"different {adj_diff:>3})  far {len(far):>3} "
              f"(same {far_same}, different {far_diff})")
    write_csv("sheets.csv",
              ["texel", "adjacent_pairs", "adjacent_same_sheet", "adjacent_diff_sheet",
               "far_pairs", "far_same_sheet", "far_diff_sheet"], rows)
    return r, det, sheet, zeros


# --------------------------------------------------------------------- figures
def figure_scan(tree, zeros, sheet_run):
    style()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.2, 5.4), height_ratios=[2.1, 1])
    u = np.linspace(U_LO, U_HI, 4000)
    d = np.interp(u, tree["u"], tree["detJ"])
    s = np.sign(d)
    ax.plot(u, np.log10(np.abs(d)), color=TEAL, lw=1.1)
    ax.fill_between(u, -12, 12, where=s > 0, color=TEAL, alpha=0.06, lw=0)
    ax.fill_between(u, -12, 12, where=s < 0, color=AMBER, alpha=0.06, lw=0)
    for z in zeros:
        ax.axvline(z, color=AMBER, lw=1.0, ls=(0, (4, 3)))
    ax.set_ylim(-0.5, 10.6)
    ax.set_xlim(U_LO, U_HI)
    ax.set_ylabel("log10 |det J|")
    ax.set_title("folds are evenly spaced in u = log(b/b_c - 1), not in b")
    for z in zeros:
        ax.annotate(f"u={z:.2f}", (z, 10.2), rotation=90, fontsize=7, color=AMBER,
                    ha="right", va="top")
    bx.set_xlim(U_LO, U_HI)
    bx.set_ylim(0, 1)
    bx.set_xlabel("u = log(b / b_c - 1)")
    bx.set_yticks([])
    b = np.linspace(ft.b_of_u(U_LO), ft.b_of_u(U_HI), 64)
    bx.plot(ft.u_of_b(b), np.full_like(b, 0.72), "|", color=AMBER, ms=11, mew=1.6)
    bx.text(U_LO + 0.2, 0.86, "64 rays, uniform in b", color=AMBER, fontsize=8)
    bx.plot(np.linspace(U_LO, U_HI, 64), np.full(64, 0.24), "|", color=TEAL, ms=11, mew=1.6)
    bx.text(U_LO + 0.2, 0.38, "64 rays, uniform in u", color=TEAL, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_fold_scan.png")
    print(f"  wrote {FIGS / 'fig6_fold_scan.png'}")

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    r, det, sheet, _ = sheet_run
    uu = np.linspace(U_LO, U_HI, 4000)
    ax.plot(uu, np.log10(np.abs(np.interp(uu, tree["u"], tree["detJ"]))), color=RULE,
            lw=1.2, zorder=1)
    order = np.argsort(r["bs"])
    ax.plot(ft.u_of_b(np.asarray(r["bs"])[order]), np.log10(np.abs(det[order])), "o",
            color=TEAL, ms=2.6, zorder=3)
    for z in zeros:
        ax.axvline(z, color=AMBER, lw=1.0, ls=(0, (4, 3)), zorder=2)
    left = ft.u_of_b(np.asarray(r["bs"])).min()
    ax.axvline(left, color=TEAL, lw=1.0, ls=":", zorder=2)
    ax.annotate(f"the audit's leftmost sample: u = {left:.2f}", (left, 7.6),
                xytext=(left + 0.4, 7.6), fontsize=7.5, color=TEAL,
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))
    ax.set_xlim(U_LO, U_HI)
    ax.set_ylim(-0.5, 10.2)
    ax.set_xlabel("u = log(b / b_c - 1)")
    ax.set_ylabel("log10 |det J|")
    ax.set_title("the audit's 160 rays (dots) against the fold structure (grey)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_audit_sheet.png")
    print(f"  wrote {FIGS / 'fig7_audit_sheet.png'}")


if __name__ == "__main__":
    print(f"camera D={D:g}, dt={DT}, u in [{U_LO}, {U_HI:.3f}]")
    tree, zeros = experiment_folds()
    experiment_samplers(zeros)
    experiment_index()
    sheet_run = experiment_sheets(zeros)
    figure_scan(tree, zeros, sheet_run)
    print("done")
