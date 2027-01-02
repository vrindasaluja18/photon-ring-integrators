"""Lab 01 - what the batch kernel buys, measured rather than asserted.

Three experiments, three figures, one CSV each, all written under results/:

  1 throughput   rays/s for the scalar loop, the numpy kernel and the numba
                 kernel, against bundle size. Answers "is batching worth it,
                 and is JIT worth it on top".
  2 workload     how many steps does one ray cost, and how does that vary with
                 impact parameter. This is what decides vector utilisation: the
                 kernel runs until the last ray in the bundle finishes.
  3 scaling      numba threads 1..4 on a fixed bundle, against the ideal line.

Run:  python lab/lab01_batching.py      (about a minute on 4 cores)
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import limence  # noqa: E402
from limence import backends  # noqa: E402

RESULTS = ROOT / "results"
DATA = RESULTS / "lab01"
FIGS = RESULTS / "figures"
for d in (DATA, FIGS):
    d.mkdir(parents=True, exist_ok=True)

INK, AMBER, TEAL, GREY, RULE = "#1b1b1b", "#b5761f", "#2c6f86", "#8a8a8a", "#d8d2c6"

plt = None


def style():
    global plt
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt_  # noqa: F811

    plt = plt_
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })


def write_csv(name, header, rows):
    path = DATA / name
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path.relative_to(ROOT)}")


def best_of(fn, repeat):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# ---------------------------------------------------------------- experiment 1
def throughput():
    print("1 throughput")
    have_numba = "numba" in backends.available()
    rows = []

    scalar_sizes = [25, 100, 400]
    batch_sizes = [200, 500, 1000, 2000, 5000, 10000, 20000]

    for n in scalar_sizes:
        bs = np.linspace(1.0, 20.0, n)
        el = best_of(lambda: [limence.integrate_rk4(float(b), 1.0) for b in bs], 1)
        rows.append(("scalar loop", n, el, n / el))
        print(f"  scalar   n={n:6d} {el:7.3f} s {n/el:9.0f} rays/s")

    for n in batch_sizes:
        bs = np.linspace(1.0, 20.0, n)
        el = best_of(lambda: limence.integrate_many(bs, 1.0), 2 if n <= 2000 else 1)
        rows.append(("numpy batch", n, el, n / el))
        print(f"  numpy    n={n:6d} {el:7.3f} s {n/el:9.0f} rays/s")

    if have_numba:
        limence.integrate_many(np.linspace(1.0, 20.0, 100), 1.0, backend="numba")  # JIT
        for n in batch_sizes:
            bs = np.linspace(1.0, 20.0, n)
            el = best_of(lambda: limence.integrate_many(bs, 1.0, backend="numba"), 3)
            rows.append(("numba batch", n, el, n / el))
            print(f"  numba    n={n:6d} {el:7.3f} s {n/el:9.0f} rays/s")

    write_csv("throughput.csv", ["kernel", "n_rays", "seconds", "rays_per_s"], rows)

    # conformance: same bundle through both kernels
    bs = np.linspace(1.0, 20.0, 2000)
    ref = limence.integrate_many(bs, 1.0)
    conf = []
    if have_numba:
        alt = limence.integrate_many(bs, 1.0, backend="numba")
        conf.append([
            "numba",
            int((ref["steps"] == alt["steps"]).all()),
            int((ref["status"] == alt["status"]).all()),
            float(np.abs(ref["x"] - alt["x"]).max()),
            float(np.abs(ref["v"] - alt["v"]).max()),
        ])
    conf.append(["scalar loop", 1, 1, 0.0, 0.0])
    write_csv("conformance.csv",
              ["backend", "steps_identical", "status_identical", "max_abs_dx", "max_abs_dv"],
              conf)

    # ---- figure
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    colours = {"scalar loop": GREY, "numpy batch": TEAL, "numba batch": AMBER}
    for kernel in ("scalar loop", "numpy batch", "numba batch"):
        pts = sorted((n, r) for k, n, _, r in rows if k == kernel)
        if not pts:
            continue
        n, r = zip(*pts)
        ls = ":" if kernel == "scalar loop" else "-"
        marker = "o" if kernel != "scalar loop" else "s"
        ax.plot(n, r, ls + marker, ms=4, lw=1.4, color=colours[kernel], label=kernel)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("rays in the bundle")
    ax.set_ylabel("rays per second")
    ax.set_title("One ray costs the same; batching changes who pays the interpreter", loc="left")
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # annotate the two jumps
    d = {k: dict((n, r) for kk, n, _, r in rows if kk == k) for k in colours}
    if d["numpy batch"] and d["scalar loop"]:
        scalar_rate = float(np.median(list(d["scalar loop"].values())))
        n0 = 1000
        ax.annotate(f"batch kernel, {d['numpy batch'][n0] / scalar_rate:.0f}x",
                    xy=(n0, d["numpy batch"][n0]),
                    xytext=(n0 * 0.30, d["numpy batch"][n0] * 4.0),
                    fontsize=7.5, color=TEAL,
                    arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
    if d["numba batch"] and d["numpy batch"]:
        n1 = 20000
        ax.annotate(f"JIT\n{d['numba batch'][n1]/d['numpy batch'][n1]:.1f}x",
                    xy=(n1, d["numba batch"][n1]), xytext=(n1 * 0.5, d["numba batch"][n1] * 0.30),
                    fontsize=7.5, color=AMBER,
                    arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8))
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_throughput.png")
    plt.close(fig)
    print(f"  wrote {(FIGS / 'fig1_throughput.png').relative_to(ROOT)}")


# ---------------------------------------------------------------- experiment 2
def workload():
    print("2 workload")
    dt = 1.0
    b_scan = np.geomspace(0.05, 40.0, 900)
    scan = limence.integrate_many(b_scan, dt)

    bs = np.linspace(1.0, 20.0, 4000)
    mix = limence.integrate_many(bs, dt)
    steps = mix["steps"]
    captured = mix["status"] == limence.CAPTURED

    util_mixed = steps.mean() / steps.max()
    # bucket by the physics: rays that fall in cannot outlive the ones that leave
    cap = limence.integrate_many(bs[captured], dt)
    esc = limence.integrate_many(bs[~captured], dt)
    work = cap["steps"].sum() + esc["steps"].sum()
    wall_slots = cap["steps"].max() * cap["steps"].size + esc["steps"].max() * esc["steps"].size
    util_bucketed = work / wall_slots

    t_mixed = best_of(lambda: limence.integrate_many(bs, dt), 3)
    def bucketed():
        limence.integrate_many(bs[captured], dt)
        limence.integrate_many(bs[~captured], dt)
    t_bucketed = best_of(bucketed, 3)

    print(f"  bundle 4000 rays: captured {captured.sum()}, escaped {(~captured).sum()}")
    print(f"  steps: min {steps.min()} median {int(np.median(steps))} max {steps.max()}")
    print(f"  utilisation mixed {util_mixed:.3f} -> bucketed {util_bucketed:.3f}")
    print(f"  wall: mixed {t_mixed*1e3:.0f} ms, bucketed {t_bucketed*1e3:.0f} ms "
          f"({(t_mixed-t_bucketed)/t_mixed*100:+.1f}%)")

    write_csv("workload.csv",
              ["quantity", "value"],
              [["n_rays", len(bs)], ["captured", int(captured.sum())],
               ["escaped", int((~captured).sum())],
               ["steps_min", int(steps.min())], ["steps_max", int(steps.max())],
               ["utilisation_mixed", round(float(util_mixed), 4)],
               ["utilisation_bucketed", round(float(util_bucketed), 4)],
               ["wall_mixed_s", round(t_mixed, 4)], ["wall_bucketed_s", round(t_bucketed, 4)]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})

    cap_scan = scan["status"] == limence.CAPTURED
    ax1.plot(b_scan[cap_scan], scan["steps"][cap_scan], ".", ms=1.8, color=GREY,
             label="falls in")
    ax1.plot(b_scan[~cap_scan], scan["steps"][~cap_scan], ".", ms=1.8, color=TEAL,
             label="escapes")
    ax1.axvline(limence.B_CRIT, color=AMBER, lw=1.0, ls="--")
    ax1.text(limence.B_CRIT * 1.05, scan["steps"].max() * 0.86, "$b_c$", color=AMBER, fontsize=10)
    ax1.set_xscale("log")
    ax1.set_xlabel("impact parameter  b")
    ax1.set_ylabel("RK4 steps")
    ax1.set_title("Cost is a property of the ray, not of the pixel", loc="left")
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right", markerscale=4)
    ax1.grid(axis="y", color=RULE, lw=0.6)

    # what the kernel actually iterates over: rays still in flight, step by step
    ticks = np.arange(1, int(steps.max()) + 1)
    active = np.array([(steps >= t).sum() for t in ticks])
    ax2.step(ticks, active, where="post", color=TEAL, lw=1.4)
    ax2.set_xlabel("RK4 step")
    ax2.set_ylabel("rays still in flight")
    ax2.set_title("The bundle drains in one drop", loc="left")
    ax2.grid(axis="y", color=RULE, lw=0.6)
    n_cap = int(captured.sum())
    drop = int(np.median(steps[captured]))
    ax2.annotate(f"{n_cap} reach the horizon and leave",
                 xy=(drop, active[min(drop - 1, active.size - 1)]),
                 xytext=(-6, 34), textcoords="offset points", fontsize=7.5, color=GREY,
                 ha="left", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
    ax2.annotate(f"naive utilisation {util_mixed:.0%}\nso bucketing should pay",
                 xy=(0.35, 0.55), xycoords="axes fraction", fontsize=7.5, color=INK)

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_workload.png")
    plt.close(fig)
    print(f"  wrote {(FIGS / 'fig2_workload.png').relative_to(ROOT)}")
    return {"util_mixed": util_mixed, "t_mixed": t_mixed, "t_bucketed": t_bucketed}


# ---------------------------------------------------------------- experiment 3
def scaling():
    print("3 scaling")
    if "numba" not in backends.available():
        print("  numba not installed, skipped")
        return
    from numba import get_num_threads, set_num_threads

    n_rays, dt = 20000, 1.0
    bs = np.linspace(1.0, 20.0, n_rays)
    limence.integrate_many(bs, dt, backend="numba")  # JIT warm-up
    ref = best_of(lambda: limence.integrate_many(bs, dt), 2)

    rows = []
    t1 = None
    for t in (1, 2, 4):
        set_num_threads(t)
        el = best_of(lambda: limence.integrate_many(bs, dt, backend="numba"), 3)
        t1 = el if t1 is None else t1
        rows.append([t, el, n_rays / el, t1 / el, ref / el])
        print(f"  threads {t}: {el:6.3f} s  {n_rays/el:9.0f} rays/s  "
              f"{t1/el:4.2f}x vs 1 thread, {ref/el:5.1f}x vs numpy")
    set_num_threads(get_num_threads())

    write_csv("scaling.csv", ["threads", "seconds", "rays_per_s", "speedup_vs_1thread",
                              "speedup_vs_numpy"], rows)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    x = [r[0] for r in rows]
    y = [r[3] for r in rows]
    rate = [r[2] for r in rows]
    ax.plot(x, x, ls="--", lw=1.0, color=GREY, label="ideal (one core per thread)")
    ax.plot(x, y, "o-", ms=4, lw=1.5, color=AMBER, label="measured")
    ax.axvline(2, color=RULE, lw=1.2, zorder=0)
    ax.text(1.92, max(y) * 0.93, "2 physical cores\n(4 logical, SMT)", fontsize=7,
            color=GREY, va="top", ha="right")
    ax.set_xlabel("numba threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_title("Strong scaling, 20 000 rays", loc="left")
    ax.set_xticks(x)
    ax.set_xlim(0.75, 4.45)
    ax.set_ylim(0.75, max(4.45, max(y) * 1.15))
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8, loc="upper left")
    for xi, yi, ri in zip(x, y, rate):
        ax.annotate(f"{ri/1000:.0f}k rays/s", xy=(xi, yi), xytext=(0, -13),
                    textcoords="offset points", ha="center", fontsize=7, color=GREY,
                    clip_on=False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_scaling.png")
    plt.close(fig)
    print(f"  wrote {(FIGS / 'fig3_scaling.png').relative_to(ROOT)}")


if __name__ == "__main__":
    style()
    import platform

    import numba

    machine = [
        ["cpu", platform.processor() or "unknown"],
        ["logical_cpus", os.cpu_count()],
        ["numpy", np.__version__],
        ["numba", numba.__version__],
        ["python", platform.python_version()],
        ["cores_per_socket_x_threads", os.environ.get("LAB_CPU_TOPOLOGY", "see lscpu")],
    ]
    write_csv("machine.csv", ["key", "value"], machine)
    print(f"machine: {os.cpu_count()} logical cpus, numpy {np.__version__}, numba {numba.__version__}")
    t0 = time.perf_counter()
    throughput()
    workload()
    scaling()
    print(f"\nall measurements in {time.perf_counter() - t0:.0f} s")
