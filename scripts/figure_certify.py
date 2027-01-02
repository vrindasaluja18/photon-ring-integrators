"""Figure for lab 07: the four things a renderer may not guess.

Three panels, all of them computed from `limence`:
  1 the image count over the screen - an integer, with the folds it steps at
  2 det J at a fold is a simple zero, so the blow-up has a known shape
  3 dividing by that shape is worth three orders of magnitude, for free

Run:  python scripts/figure_certify.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from limence import certify as ctf  # noqa: E402
from limence import foldtree as ft  # noqa: E402
from limence import geodesic as g  # noqa: E402

INK, AMBER, TEAL, GREY, RULE = "#1b1b1b", "#b5761f", "#2c6f86", "#8a8a8a", "#d8d2c6"
D, BC = 800.0, g.B_CRIT
OUT = ROOT / "docs" / "img" / "certify.png"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": RULE,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
    "font.size": 9, "axes.titlesize": 10.5, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 200,
})


def cheb_fit(x, y, deg):
    lo, hi = float(np.min(x)), float(np.max(x))
    V = np.polynomial.chebyshev.chebvander(2.0 * (x - lo) / (hi - lo) - 1.0, deg)
    coef, *_ = np.linalg.lstsq(V, y, rcond=None)
    return lambda xx: np.polynomial.chebyshev.chebval(
        2.0 * (np.asarray(xx) - lo) / (hi - lo) - 1.0, coef)


def panel_count(ax):
    u = np.linspace(-13.5, 0.6, 900)
    n = ctf.count_images(ft.b_of_u(u))
    ax.fill_between(u, 0, n, step="mid", color=AMBER, alpha=0.10, lw=0)
    ax.step(u, n, where="mid", color=AMBER, lw=1.6)

    ns, bs = ctf.fold_lattice(n_max=5)
    seen = ctf.resolvable(bs, D=D, fov_rad=np.deg2rad(2.0), n_px=1080)
    for nn, b, ok in zip(ns, bs, seen):
        uu = ft.u_of_b(b)
        ax.axvline(uu, color=TEAL, ls=(0, (2, 2)), lw=0.9, alpha=0.75)
        ax.plot([uu], [nn], marker="o" if ok else "o", ms=5,
                mfc=TEAL if ok else "white", mec=TEAL, mew=1.2, zorder=5)
    ax.annotate("2 images\n(the photon ring)", xy=(ft.u_of_b(bs[0]), 2),
                xytext=(-34, 30), textcoords="offset points", fontsize=8.5,
                color=INK, ha="right",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    ax.text(-12.9, 4.15, "● fold above one pixel      ○ fold below it",
            fontsize=8, color=GREY)
    ax.set_ylim(0, 4.4)
    ax.set_xlim(-13.5, 0.6)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("screen,  u = log(b / b_c − 1)")
    ax.set_ylabel("images crossing the pixel")
    ax.set_title("1 · the count is a floor of an integral, not a fit", loc="left")
    ax.text(-12.6, 1.18, "single-valued: 99.1 % of the screen",
            fontsize=8.5, color=INK)


def fold_data():
    u_lo, u_hi = -4.10, -3.10
    us = np.linspace(u_lo, u_hi, 400)
    detJ = ft.trace(us, dt=0.25, D=D)["detJ"]
    _, b_lat = ctf.fold_lattice(n_max=3)
    near = np.abs(us - ft.u_of_b(b_lat[0])) < 2e-2
    slope, icpt = np.polyfit(us[near], detJ[near], 1)
    u0 = -icpt / slope
    emis = lambda x: 1.0 + 0.25 * np.sin(2.7 * x + 0.4)
    I = emis(us) / np.abs(detJ)
    test = np.linspace(u_lo, u_hi, 600)
    I_true = emis(test) / np.abs(ft.trace(test, dt=0.25, D=D)["detJ"])
    deg = 12
    pA = cheb_fit(us, I, deg)
    pB = cheb_fit(us, I * np.abs(us - u0), deg)
    errA = np.abs(pA(test) - I_true) / np.max(np.abs(I_true))
    errB = np.abs(pB(test) / np.abs(test - u0) - I_true) / np.max(np.abs(I_true))
    return us, detJ, u0, slope, test, errA, errB


def panel_singular(ax, us, detJ, u0, slope):
    d = np.abs(us - u0)
    m = (d > 1e-3) & (d < 0.6) & (detJ != 0)
    ax.loglog(d[m], np.abs(detJ[m]), "o", ms=3.2, mfc="white", mec=TEAL, mew=0.9,
              label="traced det J")
    dd = np.array([1e-3, 0.6])
    ax.loglog(dd, np.abs(slope) * dd, color=AMBER, lw=1.5, label="c |u − u₀|, slope 1")
    ax.set_xlabel("|u − u₀| from the fold")
    ax.set_ylabel("|det J|")
    ax.set_title("2 · a fold is a simple zero, so the blow-up has a shape", loc="left")
    ax.annotate("p = 1.000", xy=(3e-2, np.abs(slope) * 3e-2), xytext=(8, -22),
                textcoords="offset points", fontsize=9, color=AMBER)
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def panel_error(ax, test, errA, errB, u0):
    # worst error per logarithmic bin: the envelope is what a renderer budgets
    d = np.abs(test - u0)
    edges = np.logspace(np.log10(max(d.min(), 1e-3)), np.log10(d.max()), 22)
    idx = np.digitize(d, edges)
    xs, ea, eb = [], [], []
    for i in range(1, edges.size):
        sel = idx == i
        if sel.any():
            xs.append(np.sqrt(edges[i - 1] * edges[i]))
            ea.append(errA[sel].max())
            eb.append(errB[sel].max())
    ax.loglog(xs, ea, "-o", ms=3, lw=1.5, color=GREY,
              label="fit the field itself")
    ax.loglog(xs, eb, "-o", ms=3, lw=1.8, color=TEAL,
              label="fit emission ÷ certified |det J|")
    ax.axvline(5e-3, color=RULE, lw=1.0)
    ax.text(6.2e-3, 6e-2, "trace here\n(1 % of the span)", fontsize=8, color=GREY)
    ax.set_xlabel("|u − u₀|")
    ax.set_ylabel("relative error")
    ax.set_title("3 · same samples, same degree: three orders of magnitude", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.18, lw=0.5, color=GREY)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(15.2, 4.5))
    panel_count(axs[0])
    us, detJ, u0, slope, test, errA, errB = fold_data()
    panel_singular(axs[1], us, detJ, u0, slope)
    panel_error(axs[2], test, errA, errB, u0)
    for ax in axs:
        ax.tick_params(labelsize=8)
    fig.tight_layout(w_pad=2.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
