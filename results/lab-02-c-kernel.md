# Lab 02 — a C kernel, and what the compiler flags cost

Lab 01 measured numpy and numba. This one takes the kernel out of Python entirely
and then asks the question that is usually skipped: *which* build do you ship, and
what does each one do to the answer?

```bash
python lab/lab02_c_kernel.py          # ~1 min, needs gcc or clang
```

**Machine.** AMD EPYC 9B14, 2 physical cores / 4 logical, gcc 14.2.0, numpy 2.5.5,
numba 0.68.1, Python 3.13.15. Bundle: 5 000 rays, `b ∈ [1, 20]`, `dt = 1`.

| claim | the number that settles it |
|---|---|
| C is a real step, not a rewrite | 2 511 → 7 254 rays/s, same step counts |
| gcc's *default* breaks agreement for free | 2.3e-11 → 4.7e-10 for +1.7 % speed |
| `-ffast-math` is the real win | 7 254 → 20 197 rays/s, 2.8x |
| hand-written SIMD is not worth it | measured ceiling: 2.74x at 4 wide |
| the file format is not a footnote | 15 MB bundle opens in 0.29 ms |

## 1. The kernel, and whether it agrees

`lab/c/kernel.c` is 106 lines: the same RK4, the same expression tree, one ray per
iteration with an early exit. `limence/backends_c.py` compiles it on first use into
`~/.cache/limence/`, keyed by source hash and flags, and there is no build step at
install time — if there is no compiler, `backends.available()` simply does not
offer `"c"`.

| kernel | rays/s | steps identical | max abs Δx | max abs Δv |
|---|---:|---|---:|---:|
| python loop | 18 | yes | 0 | 0 |
| numpy batch | 2 511 | yes | 0 | 0 |
| numba | 7 041 | yes | 1.8e-11 | 9.9e-14 |
| C (`-O3 -ffp-contract=off`) | 7 254 | yes | 2.3e-11 | 1.2e-12 |

Three independent implementations, 106 lines of C included, and **not one ray
changed its fate**. That is the property the whole project leans on: `steps` and
`status` are integers that come out identical, so everything downstream — fold
counts, the shadow edge, `det J` — is comparable across kernels even when the
last digits of `x` are not.

## 2. What the flags cost

![tradeoff](figures/fig5_tradeoff.png)

| build | rays/s | max abs Δx | Δ vs the exact build |
|---|---:|---:|---|
| `-O0` | 5 082 | 2.3e-11 | 0.71x speed |
| `-O3` (gcc default: `-ffp-contract=fast`) | 7 375 | **4.7e-10** | **20x worse agreement, +1.7 % speed** |
| `-O3 -ffp-contract=off` | 7 254 | 2.3e-11 | reference |
| `-O3 -ffast-math` | 20 197 | 6.6e-10 | 2.8x speed |

Two findings, and the first one is the reason this lab exists.

**gcc's default is not the reproducing one.** `-ffp-contract=fast` is on by
default at `-O3`, and it fuses `a*b + c` into an FMA, which rounds once instead of
twice. It costs 20x the agreement (2.3e-11 → 4.7e-10) and buys 1.7 % — inside the
noise of this machine. So `limence/backends_c.py` ships `-ffp-contract=off` in its
default flags: nobody should have to discover an FMA-friendly build by accident.
The conformance test is written to *both* builds (`< 1e-8`), because a distro
compiler may still fuse.

**`-ffast-math` is where the speed actually is**: 2.8x, more than any hand-written
SIMD could deliver here (see below), for 6.6e-10 — still 6 orders of magnitude
away from mattering at the shadow edge, where the *fold count* changes. It is
available but not default: `LIMENCE_CFLAGS="-O3 -march=native -ffast-math"` is a
decision you make, not one the library makes for you.

## 3. The SIMD ceiling, measured before writing intrinsics

The obvious next move is 4-wide AVX2 across rays. The kernel can't do it cleanly:
each ray leaves the loop at its own step, so a 4-lane group must mask, and lanes
that have finished still occupy issue slots. That waste is computable from data we
already have — the active-set curve from lab 01:

```
   4-wide lockstep: utilisation 0.684  ->  ceiling 2.74x
   8-wide lockstep: utilisation 0.567  ->  ceiling 4.53x
```

`utilisation = Σ_t (a(t)/n)^lanes / Σ_t [1 - (1 - a(t)/n)^lanes]`, i.e. the
fraction of lane-steps doing work if lanes are grouped at random and a lane idles
once its ray is done.

So the ceiling for hand-written AVX2 is **2.74x**, and `-ffast-math` already
delivers 2.8x with a compiler flag and no new code. Writing intrinsics would buy,
at best, nothing, and would cost 200 lines of masked FMA code that no reviewer can
check by eye. We stopped here on purpose — this is the measurement that decides
it, not an opinion about intrinsics.

(A per-ray 3-wide vectorisation of `x, y, z` is worse: three lanes of a four-lane
register is 75 % occupancy before any divergence.)

## 4. Six kernels, one bundle

![kernels](figures/fig4_kernels.png)

The full picture on one bundle: 18 → 2 511 → 7 041 → 16 720 → 20 197 rays/s. The
last doubling is `-ffast-math` on the scalar C kernel; the 2.5x before it (numpy →
C) is the cost of the ufunc layer.

## 5. The format: `.lmnb`

A trace is a data type, not a printout. `limence.io.save/load` write a 24-byte header,
a field table, aligned payload and a SHA-256 trailer; `load` mmaps it and returns
**read-only views**, so nothing is copied until you touch it.

| format | size | load |
|---|---:|---:|
| `.lmnb`, verified (default) | 15.4 MB | 17.5 ms |
| `.lmnb`, mmap only | 15.4 MB | **0.29 ms** |
| `.npz`, stored | 15.4 MB | 2.35 ms |
| `.npz`, compressed | 7.1 MB | 13.6 ms |

200 000 rays. Verifying costs one pass over the payload and is the default, because
a checksum you don't check is decoration; `verify=False` is for the case where the
checksum was checked elsewhere.

The point of the format is not the 8x against `npz` — it is that `js/limence-io.js`
reads the same bytes into `Float64Array` views with the same padding rules, and a
test shells out to node and asserts **the same 33 values across 7 fields**. A format
with one reader is a serialisation; with two it is an interface.

Two details that cost real time and are now pinned by tests:

- the payload has to be **8-byte aligned per field**, or a JS `Float64Array` view
  throws on an int8 `status` array sitting before a float64 `lam`;
- JS `%` keeps the sign of the dividend, so `-452 % 8` is `-4`, not `4` — the
  padding helper is written to be sign-safe, and the naive version silently
  misaligned every field after `steps`.

## What this lab does not show

- **No GPU.** The ceiling computation says a 4-wide lockstep is limited by
  divergence, and a GPU has 32 lanes of the same problem with hardware masking to
  hide it. That is a different measurement and a different cost model.
- **No `objdump`.** We did not prove what the compiler vectorised; we measured what
  it delivered. `-fopt-info-vec` output would be a nicer artefact and is a fair
  criticism of this section.
- **One compiler.** gcc 14.2.0 only. `-ffp-contract` defaults differ across gcc
  versions, clang and MSVC, which is exactly why the conformance test tolerates
  both builds instead of asserting one hash.
