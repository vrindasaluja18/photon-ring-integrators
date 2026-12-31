# Lab 01 — what batching actually buys

Four claims, each settled by a measurement rather than an assertion. Everything
here is reproducible with one command:

```bash
pip install "photon-ring[dev,lab]"      # numpy, numba, matplotlib, pytest
python lab/lab01_batching.py            # ~100 s, writes results/lab01/*.csv + figures
```

**Machine.** AMD EPYC 9B14, **2 physical cores, 4 logical (SMT)**, no CPU quota
(`cgroup cpu.max = max`), Debian, Python 3.13.15, numpy 2.5.5, numba 0.68.1.
Timings are best-of-N wall clock on an otherwise idle box. This is a laptop-class
measurement, not a benchmark rig; treat the absolute numbers as one data point and
the *ratios* as the result.

| claim | the number that settles it |
|---|---|
| a bundle is worth ~100x a loop | 18 rays/s → 2 650 rays/s |
| JIT is worth another 6.6x | 2 650 → 17 500 rays/s |
| the workload has no long tail | 799–1 621 steps, two populations |
| bucketing a bundle pays nothing | predicted 11%, measured −3.8% |

---

## 1. One ray costs the same; batching changes who pays the interpreter

![throughput](figures/fig1_throughput.png)

| bundle | scalar loop | numpy kernel | numba kernel |
|---:|---:|---:|---:|
| 200 | — | 1 044 rays/s | 16 857 rays/s |
| 1 000 | — | 2 032 rays/s | 16 880 rays/s |
| 5 000 | — | 2 506 rays/s | 17 098 rays/s |
| 20 000 | — | 2 654 rays/s | 17 517 rays/s |
| 400 | **18 rays/s** | — | — |

The scalar curve is flat and it is flat at 18 rays/s: that number is *pure
interpreter overhead*, about 55 ms per ray for 1 600 RK4 steps, none of it
arithmetic. The numpy kernel reaches 2 650 rays/s and stops climbing — that
plateau is where ufunc overhead per `(n,3)` operation stops dominating.

Two different wins, and it matters which one you are claiming: **110x** comes from
batching (one call per step instead of one per step per ray), **6.6x** comes from
letting a compiler own the inner loop. They are not the same optimisation and they
do not help the same code.

## 2. The workload is bimodal, and the kernel already exploits it

![workload](figures/fig2_workload.png)

At `dt = 1`, `D = 800`, every ray costs either ~800 steps (falls in) or ~1 600
steps (leaves), with a 20-step bump at `b_c` from the extra windings. There is no
long tail: the slowest ray in a 4 000-ray bundle is 1.6x the median, not 10x.

That is the whole load-balancing story, and it produced a **negative result**:

| | predicted | measured |
|---|---|---|
| naive utilisation `mean(steps)/max(steps)` | 88 % | — |
| bucket the bundle (fall in / escape) | → 98.6 % | — |
| wall clock, mixed vs bucketed | should win ~11 % | **−3.8 % (worse)** |

The prediction is wrong because the kernel compacts: each iteration builds
`ia = flatnonzero(active)` and only touches rays still in flight, so a ray that
has left costs nothing. There is no idle capacity to reclaim; the only thing
bucketing adds is an extra pass over a copy of the index array.

The lesson generalises: *utilisation is a property of the kernel, not of the
histogram.* If you pad a batch to a fixed step count (the usual GPU pattern) the
88 % is real and bucketing does pay; if you compact, it is not.

## 3. Strong scaling stops at the physical core count

![scaling](figures/fig3_scaling.png)

20 000 rays, numba kernel, `set_num_threads` varied:

| threads | time | rate | vs 1 thread | vs numpy |
|---:|---:|---:|---:|---:|
| 1 | 2.83 s | 7 060 rays/s | 1.00x | 2.7x |
| 2 | 1.60 s | 12 510 rays/s | **1.77x** | 4.7x |
| 4 | 1.15 s | 17 422 rays/s | 2.47x | 6.6x |

`nproc` says 4. `lscpu` says 2 cores × 2 threads. The measured curve bends exactly
where the physical cores end: 89 % efficiency at 2 threads, 62 % at 4. Anyone
reporting "4x on 4 cores" here would be reporting hyperthreads as cores.

## 4. Conformance: same answer, and how much of it is bitwise

2 000 rays, both kernels, same bundle (`results/lab01/conformance.csv`):

| backend | steps identical | status identical | max abs Δx | max abs Δv |
|---|---|---|---|---|
| numpy (vs scalar loop) | yes | yes | 0 | 0 |
| numba | **yes** | **yes** | 1.8e-11 | 9.9e-14 |

Positions are O(800), so 1.8e-11 is ~2e-14 relative — float64 round-off, not
disagreement. The cause is known and narrow: numpy's `npy_pow` and libm `pow`
differ in the last bit for ~5 % of arguments, and numba calls libm. Over 1 600
steps that difference is amplified to 1e-11 but never to a different *number of
steps* or a different *status*, which is what the physics actually depends on.

That is why the numba conformance test asserts a tolerance and the scalar/numpy
test asserts a hash. Claiming bitwise equality for a backend that calls a
different `pow` would be a claim nobody could keep.

---

## What this lab does not show

- No GPU, no SIMD intrinsics, no C kernel. Those are lab 02.
- No cache analysis. The kernel is bandwidth-light (18 doubles per ray per step)
  and 4 cores never saturate it, so a cachegrind run would say little here.
- One machine, one numpy build. The 110x and 6.6x ratios should survive; the
  absolute rates will not.
- Timing is wall clock, best of 2–3, on a shared sandbox. The −3.8 % in §2 is
  within the noise of this setup, which is exactly why it is reported as "no
  win" rather than "a 4 % regression".
