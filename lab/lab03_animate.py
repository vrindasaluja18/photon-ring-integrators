"""Make the animation that explains the labs: a bundle traced in lockstep.

Left  - the rays themselves, near the hole. Amber falls in, teal leaves.
Right - how many rays are still in flight, and how much of the batch slot is
        doing work. This is the picture behind lab 01 section 2 and lab 02
        section 3: the batch kernel runs until the *last* ray finishes, and a
        4-wide SIMD lane sits idle once its ray is done.

    python lab/lab03_animate.py     ->  docs/img/bundle.gif   (~40 s)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

import prt  # noqa: E402

INK, AMBER, TEAL, GREY, RULE = "#1b1b1b", "#b5761f", "#2c6f86", "#8a8a8a", "#d8d2c6"
DT, D, N_FRAMES = 1.0, 60.0, 64
OUT = ROOT / "docs" / "img" / "bundle.gif"


def acc_rows(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Same expression as prt.accel, one row per ray."""
    r = np.linalg.norm(x, axis=1)
    c = ((-3.0 * 1.0) * h) * h
    return (c[:, None] * x) / (_pow5(r))[:, None]


def _pow5(r: np.ndarray) -> np.ndarray:
    return np.power(r, 5.0)


def trace_history(b: np.ndarray, dt: float, D: float, max_steps: int):
    """RK4 in lockstep, recording every position so the animation can replay it.

    Dead rays are frozen where they died, so a trail never lies about a ray
    that had already stopped.
    """
    n = b.size
    x = np.stack([np.full(n, -D), b, np.zeros(n)], axis=1)
    v = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
    h = np.linalg.norm(np.cross(x, v), axis=1)
    alive = np.ones(n, bool)
    hist = np.full((max_steps + 1, n, 2), np.nan)
    alive_hist = np.zeros((max_steps + 1, n), bool)
    hist[0] = x[:, :2]
    alive_hist[0] = True
    for step in range(max_steps):
        a = acc_rows(x, h)
        x2, v2 = x + 0.5 * dt * v, v + 0.5 * dt * a
        a2 = acc_rows(x2, h)
        x3, v3 = x + 0.5 * dt * v2, v + 0.5 * dt * a2
        a3 = acc_rows(x3, h)
        x4, v4 = x + dt * v3, v + dt * a3
        a4 = acc_rows(x4, h)
        x_new = x + dt / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        v_new = v + dt / 6.0 * (a + 2 * a2 + 2 * a3 + a4)
        r = np.linalg.norm(x_new, axis=1)
        done = alive & ((r < 2.0) | ((r > D) & (np.sum(x_new * v_new, axis=1) > 0)))
        keep = (~done)[:, None]
        x = np.where(keep, x_new, x)
        v = np.where(keep, v_new, v)
        alive = alive & ~done
        hist[step + 1] = x[:, :2]
        alive_hist[step + 1] = alive
        if not alive.any():
            return hist[: step + 2], alive_hist[: step + 2]
    return hist, alive_hist


def main():
    b = np.concatenate([np.linspace(2.4, 5.19, 30), np.linspace(5.21, 9.0, 30)])
    hist, alive_hist = trace_history(b, DT, D, 400)
    steps = hist.shape[0] - 1
    states = prt.integrate_many(b, DT)
    captured = states["status"] == prt.CAPTURED
    n_alive = alive_hist.sum(axis=1)

    frame_idx = np.linspace(0, steps - 1, N_FRAMES).astype(int)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 4.0), gridspec_kw={"width_ratios": [1, 1]}
    )
    plt.rcParams.update({"font.size": 9})

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors=GREY)

    ax1.set_xlim(-30, 30)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title("60 rays, 30 inside $b_c$  (illustration at D = 60)", loc="left", color=INK,
                  fontsize=8.5)
    ax1.add_patch(plt.Circle((0, 0), 2.0, color=INK, zorder=3))
    ax1.add_patch(plt.Circle((0, 0), 3.0, fill=False, ls=":", ec=GREY, lw=0.8, zorder=2))
    ax1.text(0, -2.9, "horizon", ha="center", fontsize=6.5, color=GREY)

    trails = []
    for i in range(b.size):
        colour = AMBER if captured[i] else TEAL
        (line,) = ax1.plot([], [], "-", lw=0.9, color=colour, alpha=0.75)
        trails.append(line)
    dots = ax1.scatter(hist[0][:, 0], hist[0][:, 1], s=12,
                       c=[AMBER if c else TEAL for c in captured], zorder=4)

    ax2.set_xlim(0, steps)
    ax2.set_ylim(0, b.size * 1.08)
    ax2.set_xlabel("RK4 step")
    ax2.set_ylabel("rays still in flight")
    ax2.set_title("the batch runs until the last one stops", loc="left", color=INK)
    ax2.text(0.42, 0.16, "solid: rays still in flight\ndashed: useful 4-wide SIMD lanes",
             transform=ax2.transAxes, fontsize=6.8, color=GREY)
    (active_line,) = ax2.plot([], [], color=TEAL, lw=1.6)
    (lane_line,) = ax2.plot([], [], color=AMBER, lw=1.2, ls="--")
    ax2.axhline(b.size, color=RULE, lw=0.8)
    stamp = ax2.text(0.98, 0.03, "", transform=ax2.transAxes, ha="right",
                     fontsize=7.5, color=INK, family="monospace")

    def update(k):
        step = frame_idx[k]
        for i, line in enumerate(trails):
            seg = hist[: step + 1, i, :]
            seg = seg[~np.isnan(seg[:, 0])]
            line.set_data(seg[:, 0], seg[:, 1])
        here = hist[step]
        keep = ~np.isnan(here[:, 0])
        dots.set_offsets(here[keep])
        active_line.set_data(np.arange(step + 1), n_alive[: step + 1])
        # what a 4-wide lockstep lane would be doing: whole lanes busy only when
        # all four of their rays are still in flight
        lane = (n_alive[: step + 1] / b.size) ** 4 * b.size
        lane_line.set_data(np.arange(step + 1), lane)
        stamp.set_text(f"step {step:4d}   active {n_alive[step]:2d}/60")
        return trails + [dots, active_line, lane_line, stamp]

    anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=60, blit=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    anim.save(OUT, writer=PillowWriter(fps=16))
    print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1e6:.1f} MB, {steps} steps)")


if __name__ == "__main__":
    main()
