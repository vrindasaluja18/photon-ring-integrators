"""The batched kernel must be the scalar kernel, not a second implementation.

These tests are bitwise, not approximate: the same expression tree evaluated on
one row must produce the same bits as evaluating it on a vector. Anything less
lets the two paths drift apart by an ulp and then, near b_c where the dynamics
amplify, by 1e-9.
"""

import doctest
import hashlib
import time

import numpy as np
import pytest

import limence
from limence import CAPTURED, ESCAPED, TRUNCATED
from limence import geodesic as g

# captured, near-critical on both sides, escaped, lambdas of the slow kind
B_VALUES = [
    0.5,
    2.0,
    4.0,
    5.0,
    g.B_CRIT * (1.0 - 1e-6),
    g.B_CRIT * (1.0 + 1e-6),
    6.0,
    12.0,
    20.0,
    100.0,
]


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("dt", [1.0, 0.5, 0.25])
def test_batch_is_bitwise_identical_to_the_scalar_loop(dt):
    bs = np.asarray(B_VALUES)
    batch = g.integrate_many(bs, dt)
    for i, b in enumerate(bs):
        ref = g.integrate_rk4(b, dt)
        assert int(batch["steps"][i]) == ref["steps"], f"b={b}"
        assert np.array_equal(batch["x"][i], ref["x"]), f"b={b} x"
        assert np.array_equal(batch["v"][i], ref["v"]), f"b={b} v"


def test_payload_hash_matches_the_scalar_loop():
    bs = np.asarray(B_VALUES)
    batch = g.integrate_many(bs, 0.5)
    refs = [g.integrate_rk4(b, 0.5) for b in bs]
    xs = np.stack([r["x"] for r in refs])
    vs = np.stack([r["v"] for r in refs])
    assert digest(batch["x"], batch["v"]) == digest(xs, vs)


def test_status_codes_follow_the_physics():
    bs = np.array([0.5 * g.B_CRIT, 2.0 * g.B_CRIT])
    out = g.integrate_many(bs, 1.0)
    assert out["status"][0] == CAPTURED
    assert out["status"][1] == ESCAPED
    assert out["status"].dtype == np.int8
    assert set(limence.STATUS_NAMES) == {ESCAPED, CAPTURED, TRUNCATED}


def test_truncation_is_reported_not_silent():
    # one step of budget is not enough to leave from D = 800
    out = g.integrate_many([20.0], 0.5, lam_max=1.0)
    assert out["status"][0] == TRUNCATED
    assert int(out["steps"][0]) == 2


def test_scalar_input_gives_a_batch_of_one():
    out = g.integrate_many(6.0, 0.5)
    assert out["x"].shape == (1, 3)
    assert out["status"].shape == (1,)


def test_out_buffer_is_reused_and_reset():
    buf = g.integrate_many([20.0, 20.0], 0.5)
    before = buf["steps"].copy()
    again = g.integrate_many([20.0, 20.0], 0.5, out=buf)
    assert again is buf
    assert np.array_equal(again["steps"], before)
    # a much cheaper bundle into the same buffer must not inherit old counters
    cheap = g.integrate_many([0.5, 0.5], 0.5, out=buf)
    assert np.all(cheap["steps"] < before[0])


def test_dt_must_be_positive():
    with pytest.raises(ValueError):
        g.integrate_many([6.0], 0.0)


def test_out_shape_mismatch_raises():
    bad = {
        "x": np.empty((2, 3)),
        "v": np.empty((2, 3)),
        "h": np.empty(2),
        "E": np.empty(2),
        "steps": np.zeros(2, np.int32),
        "lam": np.zeros(2),
        "status": np.zeros(2, np.int8),
    }
    with pytest.raises(ValueError):
        g.integrate_many([6.0], 0.5, out=bad)


def test_status_uses_the_camera_distance():
    """Regression: the escape threshold was hard-coded to 0.9 * 800."""
    assert g.integrate_rk4(12.0, 1.0, D=100.0)["status"] == "escaped"
    assert g.integrate_many([12.0], 1.0, D=100.0)["status"][0] == ESCAPED


def test_batch_throughput_smoke():
    bs = np.linspace(1.0, 30.0, 5000)
    t0 = time.perf_counter()
    out = g.integrate_many(bs, 1.0)
    elapsed = time.perf_counter() - t0
    assert out["x"].shape == (5000, 3)
    assert elapsed < 10.0, f"{elapsed:.1f}s for 5000 rays - something regressed"


def test_package_doctest():
    failures, _ = doctest.testmod(limence, verbose=False)
    assert failures == 0
