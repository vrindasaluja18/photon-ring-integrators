"""Ray differentials: exact in free space, and consistent with finite differences."""

import numpy as np
import pytest

from limence import geodesic as g
from limence import tangent as t


def test_free_space_footprint_is_identity():
    r = t.ray_differential(40.0, dt=1.0, m=0.0)
    assert abs(r["detJ"] - 1.0) < 1e-12
    assert r["folds"] == 0


def test_tangent_propagation_matches_finite_differences():
    """The whole point of the tangent propagator: no finite-difference noise."""
    b, dt, eps = 20.0, 0.5, 1e-6
    r = t.ray_differential(b, dt=dt)

    def endpoint(dy, dz):
        """Full trajectory, no tangents: the thing ray_differential linearises."""
        x, v = g.initial_conditions(b)
        v = v + np.array([0.0, dy, dz])
        zero = np.zeros((3, 2))
        h, _ = g.conserved(x, v)
        for _ in range(r["steps"]):
            x, v, zero, _ = t._rk4_aug(x, v, zero, np.zeros((3, 2)), h, dt)
        return v

    v0 = endpoint(0.0, 0.0)
    cols = []
    for d in (np.array([eps, 0.0]), np.array([0.0, eps])):
        cols.append((endpoint(*d) - v0) / eps)
    e1, e2 = t._sky_basis(v0)
    W = np.array([[np.dot(cols[0], e1), np.dot(cols[1], e1)],
                  [np.dot(cols[0], e2), np.dot(cols[1], e2)]])
    # Finite differences are the *less* accurate side here (eps = 1e-6, strongly
    # nonlinear map), so this pins agreement, not precision.
    assert abs(np.linalg.det(W) - r["detJ"]) / abs(r["detJ"]) < 2e-3


def test_footprint_grows_towards_the_critical_curve():
    ds = [abs(t.ray_differential(b, dt=1.0)["detJ"]) for b in (40.0, 20.0, 10.0)]
    assert ds[0] < ds[1] < ds[2]


def test_fold_count_increases_near_the_critical_curve():
    near = t.ray_differential(5.2, dt=0.5)["folds"]
    far = t.ray_differential(40.0, dt=0.5)["folds"]
    assert near > far


@pytest.mark.parametrize("b", [20.0, 6.0])
def test_benettin_qr_conserves_the_volume_identity(b):
    r = t.lyapunov_qr(b, dt=0.5)
    assert r["died"] == 0
    # a null congruence in vacuum is area preserving up to the plane restriction
    assert abs(np.sum(r["exponents"])) < 0.05
