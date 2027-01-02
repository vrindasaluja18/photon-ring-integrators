"""Benchmarks for the hot paths. Run with `asv run`, or directly:

    python benchmarks/bench_kernels.py        # prints a table, no asv needed

Two rules for anything added here:
  * the bundle is built outside the timed block, so the benchmark measures the
    kernel and not the array constructor
  * every benchmark takes a size parameter, so asv tracks the slope and not
    just one number that could be a cache artefact
"""

import numpy as np

import limence


class Kernels:
    params = [[200, 2000, 20000]]
    param_names = ["n_rays"]

    def setup(self, n_rays):
        self.b = np.linspace(1.0, 20.0, n_rays)

    def time_integrate_many(self, n_rays):
        limence.integrate_many(self.b, 1.0)

    def peakmem_integrate_many(self, n_rays):
        limence.integrate_many(self.b, 1.0)

    def time_integrate_many_into_out(self, n_rays):
        out = {
            "x": np.empty((n_rays, 3)), "v": np.empty((n_rays, 3)),
            "h": np.empty(n_rays), "E": np.empty(n_rays),
            "steps": np.zeros(n_rays, np.int32), "lam": np.zeros(n_rays),
            "status": np.zeros(n_rays, np.int8),
        }
        limence.integrate_many(self.b, 1.0, out=out)


class Tangents:
    params = [[6, 12, 20]]
    param_names = ["b"]

    def time_ray_differential(self, b):
        limence.ray_differential(b, 0.5)



class Io:
    params = [[2000, 200000]]
    param_names = ["n_rays"]

    def setup(self, n_rays):
        self.out = limence.integrate_many(np.linspace(1.0, 20.0, n_rays), 1.0)
        self.path = f"/tmp/bench_{n_rays}.lmnb"
        limence.io.save(self.path, **self.out)

    def time_save(self, n_rays):
        limence.io.save(self.path, **self.out)

    def time_load_mmap(self, n_rays):
        limence.io.load(self.path, verify=False)

    def time_load_verified(self, n_rays):
        limence.io.load(self.path, verify=True)


if __name__ == "__main__":
    import time

    print(f"{'benchmark':34s} {'n':>7s} {'best':>10s}")
    for n in (200, 2000, 20000):
        b = np.linspace(1.0, 20.0, n)
        best = min(
            (lambda: (time.perf_counter(), limence.integrate_many(b, 1.0), time.perf_counter()))()
            for _ in range(2)
        )
        times = []
        for _ in range(3):
            t0 = time.perf_counter(); limence.integrate_many(b, 1.0); times.append(time.perf_counter() - t0)
        print(f"{'integrate_many':34s} {n:7d} {min(times)*1e3:9.2f}ms")
