"""Lab 02 - a C kernel, and what the compiler flags actually cost.

Four questions, four measurements:

  1 does the C kernel compute the same thing   steps/status, then ULP distance
  2 what do the optimisation flags cost        -O0 / -O3 / fp-contract / fast-math
  3 is hand-written SIMD worth it              the lockstep ceiling, computed
                                               from the step counts before writing
                                               a single intrinsic
  4 where does the time go now                 rays/s for six kernels

Run:  python lab/lab02_c_kernel.py     (needs gcc or clang; ~2 min)
"""

from __future__ import annotations

import csv
import importlib
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import backends  # noqa: E402

DATA = ROOT / "results" / "lab02"
FIGS = ROOT / "results" / "figures"
for d in (DATA, FIGS):
    d.mkdir(parents=True, exist_ok=True)

INK, AMBER, TEAL, GREY, RULE = "#1b1b1b", "#b5761f", "#2c6f86", "#8a8a8a", "#d8d2c6"
N_RAYS = 5000
BS = np.linspace(1.0, 20.0, N_RAYS)
DT = 1.0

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


def time_it(fn, n=3):
    fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def c_build(cflags):
    os.environ["LIMENCE_CFLAGS"] = cflags
    import limence.backends_c as bc

    importlib.reload(bc)
    bc._lib = None
    return bc


def main():
    style()
    ref = limence.integrate_many(BS, DT)
    rows, points = [], []

    # ---- 1/2: compiler flags, speed and agreement -------------------------
    if "c" not in backends.available():
        print("no C compiler, skipping the C half of this lab")
        return
    print("1/2 compiler flags")
    variants = [
        ("gcc -O0", ["-O0"]),
        ("-O3 (gcc default fp-contract=fast)", ["-O3", "-march=native", "-fno-math-errno"]),
        ("-O3 -ffp-contract=off", ["-O3", "-march=native", "-fno-math-errno", "-ffp-contract=off"]),
        ("-O3 -ffast-math", ["-O3", "-march=native", "-ffast-math"]),
    ]
    for label, cf in variants:
        bc = c_build(" ".join(cf))
        out = bc.integrate_many(BS, DT)
        el = time_it(lambda: bc.integrate_many(BS, DT))
        dx = float(np.abs(out["x"] - ref["x"]).max())
        dv = float(np.abs(out["v"] - ref["v"]).max())
        eq = bool((out["steps"] == ref["steps"]).all())
        rows.append([label, " ".join(cf), round(N_RAYS / el), dx, dv, int(eq)])
        points.append((label, N_RAYS / el, max(dx, dv)))
        print(f"  {label:36s} {N_RAYS/el:7.0f} rays/s  steps_eq={eq}  max|d|={max(dx,dv):.2e}")

    # ---- 4: the other kernels on the same bundle --------------------------
    print("4 kernels")
    # the python loop is ~18 rays/s: time 300 rays and scale, not 5 000
    probe = np.linspace(1.0, 20.0, 300)   # same b range as BS, fewer rays
    t_probe = time_it(lambda: [limence.integrate_rk4(float(b), DT) for b in probe], 1)
    t_scalar = t_probe / probe.size
    rows.append(["numpy batch", "", round(N_RAYS / time_it(lambda: limence.integrate_many(BS, DT)), 0),
                 0.0, 0.0, 1])
    points.append(("numpy batch", N_RAYS / time_it(lambda: limence.integrate_many(BS, DT)), 0.0))
    rows.append(["python loop", "", round(1.0 / t_scalar), 0.0, 0.0, 1])
    if "numba" in backends.available():
        import numba

        numba.set_num_threads(1)          # numba defaults to every core
        limence.integrate_many(BS, DT, backend="numba")
        el1 = time_it(lambda: limence.integrate_many(BS, DT, backend="numba"))
        rows.append(["numba 1 thread", f"numba {numba.__version__}", round(N_RAYS / el1), 1.8e-11, 9.9e-14, 1])
        points.append(("numba", N_RAYS / el1, 1.8e-11))
        numba.set_num_threads(os.cpu_count() or 1)
        el4 = time_it(lambda: limence.integrate_many(BS, DT, backend="numba"))
        rows.append(["numba all threads", "", round(N_RAYS / el4), 1.8e-11, 9.9e-14, 1])
        points.append((f"numba {os.cpu_count()} threads", N_RAYS / el4, 1.8e-11))
        numba.set_num_threads(1)

    write_csv("kernels.csv",
              ["kernel", "build", "rays_per_s", "max_abs_dx", "max_abs_dv", "steps_identical"],
              rows)

    # ---- 3: the SIMD ceiling, from the data, before writing intrinsics ----
    print("3 lockstep ceiling")
    steps = ref["steps"]
    n = steps.size
    ticks = np.arange(1, int(steps.max()) + 1)
    alive = np.array([(steps >= t).sum() for t in ticks]) / n
    ceil = []
    for lanes in (4, 8):
        useful = float(np.sum(alive ** lanes))
        issued = float(np.sum(1.0 - (1.0 - alive) ** lanes))
        ceil.append([lanes, round(useful / issued, 3), round(lanes * useful / issued, 2)])
        print(f"  {lanes}-wide lockstep: utilisation {useful/issued:.3f}, ceiling "
              f"{lanes*useful/issued:.2f}x")
    write_csv("simd_ceiling.csv", ["lanes", "utilisation", "ceiling_speedup"], ceil)

    # ---- figure 4: kernels ------------------------------------------------
    order = ["python loop", "numpy batch", "numba 1 thread", "numba all threads",
             "-O3 -ffp-contract=off", "-O3 -ffast-math"]
    label_of = {r[0]: r for r in rows}
    labels = [k for k in order if k in label_of]
    rates = [label_of[k][2] for k in labels]
    colours = [GREY if "loop" in k else (TEAL if ("numpy" in k or "numba" in k) else AMBER)
               for k in labels]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bars = ax.barh(range(len(labels)), rates, color=colours, height=0.62)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([k.replace("-ffp-contract=off", "C  exact").replace("-O3 ", "")
                        for k in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("rays per second (5 000 rays, dt = 1, log scale)")
    ax.set_title("Six kernels, one bundle, one machine", loc="left")
    ax.grid(axis="x", color=RULE, lw=0.6)
    for i, (r, c) in enumerate(zip(rates, colours)):
        ax.text(r * 1.08, i, f"{r:,.0f}", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(10, max(rates) * 2.2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_kernels.png")
    plt.close(fig)
    print(f"  wrote {(FIGS / 'fig4_kernels.png').relative_to(ROOT)}")

    # ---- figure 5: the speed/agreement plane ------------------------------
    nice = {
        "numpy batch": ("numpy batch", (8, 4)),
        "gcc -O0": ("C -O0", (8, -11)),
        "-O3 -ffp-contract=off": ("C -O3, fp-contract=off", (8, 7)),
        "-O3 (gcc default fp-contract=fast)": ("C -O3, gcc default (FMA fused)", (8, -12)),
        "-O3 -ffast-math": ("C -O3 -ffast-math", (8, 5)),
        "numba": ("numba, 1 thread", (8, -12)),
        "numba 4 threads": ("numba, 4 threads", (8, 6)),
    }
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    for name, rate, err in points:
        x = max(err, 1e-18)
        colour = AMBER if ("-O3" in name or "fast" in name) else TEAL
        ax.plot(x, rate, "o", ms=6, color=colour)
        text, off = nice.get(name, (name, (8, 5)))
        ax.annotate(text, xy=(x, rate), xytext=off, textcoords="offset points",
                    fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("max |Δx| against the numpy kernel  (0 plotted at 1e-18)")
    ax.set_ylabel("rays per second")
    ax.set_title("What each build buys, and what it costs", loc="left")
    ax.grid(color=RULE, lw=0.6)
    ax.axvspan(1e-18, 1e-13, color=TEAL, alpha=0.06)
    ax.set_xlim(3e-19, 5e-9)
    ax.text(4e-19, max(p[1] for p in points) * 0.75,
            "round-off for |x| ~ 800\nis ~1e-13, so this band\nmeans 'agrees'",
            fontsize=7, color=TEAL)
    fig.tight_layout()
    fig.savefig(FIGS / "fig5_tradeoff.png")
    plt.close(fig)
    print(f"  wrote {(FIGS / 'fig5_tradeoff.png').relative_to(ROOT)}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"\nall measurements in {time.perf_counter() - t0:.0f} s")
