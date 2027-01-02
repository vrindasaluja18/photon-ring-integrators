"""A C backend for :func:`limence.integrate_many`, compiled at first use.

There is no build step at install time: the kernel is compiled into
`~/.cache/limence/` the first time you ask for it, and cached by source hash and
compiler flags. If no compiler is found, `backends.available()` simply does not
offer `"c"` and everything else keeps working.

    >>> limence.integrate_many(b, dt, backend="c")        # doctest: +SKIP

`LIMENCE_CFLAGS` overrides the compile flags, which is how the lab compares
`-O3 -march=native` against `-ffast-math` (results/lab02-c-kernel.md).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ._types import TRUNCATED

name = "c"

_SRC = Path(__file__).resolve().parents[2] / "lab" / "c" / "kernel.c"
_DEFAULT_CFLAGS = ["-O3", "-march=native", "-fno-fast-math", "-fno-math-errno"]

_lib: ctypes.CDLL | None = None


def compiler() -> str | None:
    """The C compiler this backend would use, or None."""
    for candidate in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def flags() -> list[str]:
    override = os.environ.get("LIMENCE_CFLAGS")
    return override.split() if override else list(_DEFAULT_CFLAGS)


def available() -> bool:
    return compiler() is not None and _SRC.exists()


def build(verbose: bool = False) -> Path:
    """Compile the kernel into the cache directory and return the .so path."""
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (set CC or install gcc/clang)")
    source = _SRC.read_bytes()
    key = hashlib.sha256(source + cc.encode() + " ".join(flags()).encode()).hexdigest()[:16]
    cache = Path(os.environ.get("LIMENCE_CACHE", Path.home() / ".cache" / "limence"))
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"limence_kernel_{key}.so"
    if so.exists():
        return so
    # build in a temp dir, then rename: two processes may race, and a partial
    # .so loaded by ctypes is a segfault, not an exception
    with tempfile.TemporaryDirectory() as tmp:
        tmp_so = Path(tmp) / so.name
        cmd = [cc, *flags(), "-shared", "-fPIC", "-o", str(tmp_so), str(_SRC), "-lm"]
        if verbose:
            print(" ".join(cmd))
        subprocess.run(cmd, check=True, capture_output=True)
        os.replace(tmp_so, so) if tmp_so.exists() else shutil.copy(tmp_so, so)
    return so


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(str(build()))
    lib.prt_trace.restype = None
    lib.prt_trace.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,          # bs, n
        ctypes.c_double, ctypes.c_double,          # dt, D
        ctypes.c_double, ctypes.c_double,          # lam_max, m
        ctypes.c_void_p, ctypes.c_void_p,          # x, v
        ctypes.c_void_p, ctypes.c_void_p,          # h, E
        ctypes.c_void_p, ctypes.c_void_p,          # steps, lam
        ctypes.c_void_p,                           # status
    ]
    _lib = lib
    return lib


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def integrate_many(b, dt, D=800.0, lam_max=2.0e5, m=1.0, out=None):
    """Same contract as :func:`limence.integrate_many`; see that docstring."""
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    b_arr = np.ascontiguousarray(np.atleast_1d(np.asarray(b, dtype=np.float64)))
    n = b_arr.size
    if out is None:
        out = {
            "x": np.empty((n, 3), dtype=np.float64),
            "v": np.empty((n, 3), dtype=np.float64),
            "h": np.empty(n, dtype=np.float64),
            "E": np.empty(n, dtype=np.float64),
            "steps": np.zeros(n, dtype=np.int32),
            "lam": np.zeros(n, dtype=np.float64),
            "status": np.zeros(n, dtype=np.int8),
        }
    if out["x"].shape != (n, 3) or out["v"].shape != (n, 3) or out["h"].shape != (n,):
        raise ValueError(f"out arrays do not match a batch of {n} rays")
    out["status"][:] = TRUNCATED

    lib = _load()
    lib.prt_trace(
        _ptr(b_arr), n, float(dt), float(D), float(lam_max), float(m),
        _ptr(out["x"]), _ptr(out["v"]), _ptr(out["h"]), _ptr(out["E"]),
        _ptr(out["steps"]), _ptr(out["lam"]), _ptr(out["status"]),
    )
    return out
