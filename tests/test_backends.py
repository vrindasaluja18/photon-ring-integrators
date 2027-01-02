"""A second kernel has to earn its place: same answers, stated tolerance.

The numpy kernel is the reference. The numba kernel is checked against it on
what the physics uses - the number of steps and the fate of each ray - and on
the state with a tolerance, because it calls libm `pow` where numpy calls
`npy_pow` (see results/lab-01-batching.md section 4).
"""

import numpy as np
import pytest

import limence
from limence import backends

requires_numba = pytest.mark.skipif(
    "numba" not in backends.available(), reason="numba is not installed"
)


def test_numpy_is_always_available():
    assert backends.available()[0] == "numpy"
    assert backends.get("numpy") is not None


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="unknown backend"):
        limence.integrate_many([6.0], 0.5, backend="does-not-exist")


def test_registering_a_backend():
    seen = {}

    def fake(b, dt, D=800.0, lam_max=2.0e5, m=1.0, out=None):
        seen["n"] = np.atleast_1d(b).size
        return limence.integrate_many(b, dt, D=D, lam_max=lam_max, m=m, out=out)

    backends.register("pass-through", fake)
    try:
        out = limence.integrate_many([6.0, 7.0], 0.5, backend="pass-through")
        assert seen["n"] == 2
        assert out["x"].shape == (2, 3)
    finally:
        backends._REGISTRY.pop("pass-through", None)


@requires_numba
def test_numba_agrees_with_numpy_on_the_physics():
    bs = np.linspace(1.0, 20.0, 500)
    ref = limence.integrate_many(bs, 1.0)
    alt = limence.integrate_many(bs, 1.0, backend="numba")
    assert np.array_equal(ref["steps"], alt["steps"])
    assert np.array_equal(ref["status"], alt["status"])
    assert alt["status"].dtype == np.int8


@requires_numba
def test_numba_state_agrees_to_roundoff():
    bs = np.linspace(1.0, 20.0, 500)
    ref = limence.integrate_many(bs, 1.0)
    alt = limence.integrate_many(bs, 1.0, backend="numba")
    # |x| ~ 800, so this is ~1e-14 relative: libm pow vs npy_pow, amplified
    assert np.abs(ref["x"] - alt["x"]).max() < 1e-9
    assert np.abs(ref["v"] - alt["v"]).max() < 1e-9


@requires_numba
def test_numba_validates_its_inputs():
    with pytest.raises(ValueError):
        limence.integrate_many([6.0], 0.0, backend="numba")
    bad = {
        "x": np.empty((2, 3)), "v": np.empty((2, 3)), "h": np.empty(2),
        "E": np.empty(2), "steps": np.zeros(2, np.int32), "lam": np.zeros(2),
        "status": np.zeros(2, np.int8),
    }
    with pytest.raises(ValueError):
        limence.integrate_many([6.0], 0.5, backend="numba", out=bad)


requires_c = pytest.mark.skipif(
    "c" not in backends.available(), reason="no C compiler available"
)


@requires_c
def test_c_agrees_with_numpy_on_the_physics():
    bs = np.linspace(1.0, 20.0, 500)
    ref = limence.integrate_many(bs, 1.0)
    alt = limence.integrate_many(bs, 1.0, backend="c")
    assert np.array_equal(ref["steps"], alt["steps"])
    assert np.array_equal(ref["status"], alt["status"])


@requires_c
def test_c_state_agrees_to_roundoff():
    # gcc's default -ffp-contract=fast fuses a*b+c into FMA, which moves the
    # last bits: 4.7e-10 on |x| ~ 800 at this bundle size, against 2.3e-11 with
    # -ffp-contract=off. The tolerance is loose enough for either build.
    bs = np.linspace(1.0, 20.0, 500)
    ref = limence.integrate_many(bs, 1.0)
    alt = limence.integrate_many(bs, 1.0, backend="c")
    assert np.abs(ref["x"] - alt["x"]).max() < 1e-8
    assert np.abs(ref["v"] - alt["v"]).max() < 1e-8


@requires_c
def test_c_validates_its_inputs():
    with pytest.raises(ValueError):
        limence.integrate_many([6.0], 0.0, backend="c")
    bad = {
        "x": np.empty((2, 3)), "v": np.empty((2, 3)), "h": np.empty(2),
        "E": np.empty(2), "steps": np.zeros(2, np.int32), "lam": np.zeros(2),
        "status": np.zeros(2, np.int8),
    }
    with pytest.raises(ValueError):
        limence.integrate_many([6.0], 0.5, backend="c", out=bad)
