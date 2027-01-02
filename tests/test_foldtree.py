"""The fold index: it finds the folds, and it says what it cannot certify."""

import numpy as np
import pytest

from limence import foldtree as ft
from limence import geodesic as g

U_LO, U_HI, DT = -12.0, ft.U_HI, 0.5

# the reference: `python lab/lab04_fold_index.py`, dt = 0.5, D = 800
REFERENCE = np.array([-10.16194, -6.69649, -3.48259])


def test_u_and_b_are_inverses():
    b = np.array([5.2, 6.0, 20.0])
    assert np.allclose(ft.b_of_u(ft.u_of_b(b)), b, rtol=1e-14)
    assert np.allclose(ft.u_of_b(ft.b_of_u(np.array([-3.0, 0.0]))),
                       [-3.0, 0.0], rtol=1e-14)


def test_the_index_finds_the_three_folds():
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=64, dt=DT, D=800.0)
    q = ft.query(tree, tol=1e-4)
    assert q["brackets"] == 3
    assert np.allclose(q["zeros_u"], REFERENCE, atol=1e-3)


def test_every_bracket_is_a_certificate():
    """A reported zero is surrounded by opposite signs: IVT, not a heuristic."""
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=64, dt=DT, D=800.0)
    q = ft.query(tree, tol=1e-4)
    eps = 10.0 * q["width"]
    d = ft.trace(np.concatenate([q["zeros_u"] - eps, q["zeros_u"] + eps]),
                 dt=DT, D=800.0)["detJ"]
    n = q["zeros_u"].size
    assert np.all(np.sign(d[:n]) * np.sign(d[n:]) < 0.0)


def test_folds_are_evenly_spaced_in_u():
    """The spacing is what makes uniform-in-b exponentially wasteful."""
    tree = ft.build(u_lo=-12.0, u_hi=U_HI, n=64, dt=DT, D=800.0)
    zeros = ft.query(tree, tol=1e-5)["zeros_u"]
    gaps = np.diff(zeros)
    assert np.all(np.abs(gaps - gaps.mean()) < 0.4)
    assert 2.9 < gaps.mean() < 3.5


def test_mass_instancing_is_exact():
    """det J(b; m) = det J(b/m; 1) with lambda, dt and D scaled by m."""
    u = np.linspace(-11.0, -3.0, 17)
    d1 = ft.trace(u, dt=0.5, D=800.0, m=1.0)["detJ"]
    d2 = ft.trace(u, dt=1.0, D=1600.0, m=2.0)["detJ"]
    assert np.allclose(d1, d2, rtol=1e-10, atol=0.0)


def test_instance_moves_b_and_nothing_else():
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=16, dt=DT, D=800.0)
    inst = ft.instance(tree, m=3.0)
    assert np.allclose(inst["b"], 3.0 * tree["b"], rtol=1e-14)
    assert np.array_equal(inst["detJ"], tree["detJ"])
    assert ft._brackets(inst["detJ"]).tolist() == ft._brackets(tree["detJ"]).tolist()


def test_traversal_prunes_almost_everything():
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=64, dt=DT, D=800.0)
    leaves = ft.sweep(tree, levels=[0])[0]
    assert leaves["nodes"] == 64
    assert leaves["admitted"] == 3          # one leaf per fold, and nothing else
    assert leaves["pruned"] >= 55


def test_sampling_in_u_beats_sampling_in_b():
    """64 rays, same screen, same code: 3 brackets against 1."""
    b = np.linspace(ft.b_of_u(U_LO), ft.b_of_u(U_HI), 64)
    db = ft.trace(ft.u_of_b(b), dt=DT, D=800.0)["detJ"]
    du = ft.trace(np.linspace(U_LO, U_HI, 64), dt=DT, D=800.0)["detJ"]
    assert ft._brackets(db).size == 1
    assert ft._brackets(du).size == 3


def test_the_deepest_fold_needs_a_finer_step():
    """An honest limit: at dt = 0.5 the integrator, not the sampler, sets the count."""
    coarse = ft.build(u_lo=-14.0, u_hi=U_HI, n=32, dt=0.5, D=800.0)
    fine = ft.build(u_lo=-14.0, u_hi=U_HI, n=32, dt=0.125, D=800.0)
    assert ft._brackets(fine["detJ"]).size == ft._brackets(coarse["detJ"]).size + 1


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_step_is_rejected(bad):
    with pytest.raises(ValueError):
        ft.trace([0.0], dt=bad)


def test_batched_det_j_matches_the_scalar_path():
    """One row per ray must be the same number as one ray per call."""
    from limence import tangent as t

    bs = [20.0, 6.0, 5.25]
    batch = t.ray_differential_many(bs, dt=0.5)
    for i, b in enumerate(bs):
        one = t.ray_differential(b, dt=0.5)
        assert batch["steps"][i] == one["steps"]
        assert batch["folds"][i] == one["folds"]
        assert abs(batch["detJ"][i] - one["detJ"]) <= 1e-12 * abs(one["detJ"])


def test_free_space_has_no_folds():
    tree = ft.build(u_lo=U_LO, u_hi=U_HI, n=16, dt=DT, D=800.0, m=0.0)
    assert np.all(tree["detJ"] > 0.0)
    assert ft.query(tree)["brackets"] == 0
    assert abs(np.median(tree["detJ"]) - 1.0) < 1e-12
