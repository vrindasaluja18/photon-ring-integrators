"""The certificates say what is decidable, so the model never has to guess it."""

import numpy as np
import pytest

from limence import certify as ctf
from limence import foldtree as ft
from limence import geodesic as g

BC = g.B_CRIT


@pytest.fixture(scope="module")
def lattice():
    return ctf.fold_lattice(n_max=4)


def test_the_lattice_is_where_the_turn_is_n_pi(lattice):
    ns, bs = lattice
    assert list(ns) == [2, 3, 4]
    for n, b in zip(ns, bs):
        assert ctf.turning(b) / np.pi == pytest.approx(n, abs=1e-6)


def test_the_lattice_matches_the_traced_fold(lattice):
    # lab 06 / lab 04 both place the outermost fold near u = -3.48
    _, bs = lattice
    assert ft.u_of_b(bs[0]) == pytest.approx(-3.48, abs=0.01)


def test_images_are_counted_not_fitted(lattice):
    _, bs = lattice
    assert int(ctf.count_images(bs[0] * 1.0001)) == 1      # just outside the fold
    assert int(ctf.count_images(bs[0] * 0.9999)) == 2      # just inside it
    assert int(ctf.count_images(bs[1] * 0.9999)) == 3
    assert int(ctf.count_images(BC * 0.9)) == 0            # captured: no image
    # monotone: deeper is never fewer images
    b = np.linspace(BC * 1.0002, 3 * BC, 32)
    n = ctf.count_images(b)
    assert np.all(np.diff(n) <= 0)


def test_the_tile_tests_are_sound(lattice):
    _, bs = lattice
    assert ctf.crosses_fold(bs[0] * 0.999, bs[0] * 1.001)      # straddles the fold
    assert not ctf.crosses_fold(bs[0] * 1.05, bs[0] * 1.20)    # entirely above it
    assert ctf.multi_image(bs[0] * 0.999, bs[0] * 1.001)       # two images inside
    assert not ctf.multi_image(bs[0] * 1.05, bs[0] * 1.20)     # one image only
    assert ctf.multi_image(BC * 0.5, BC * 1.5)                 # crosses b_c


def test_resolvable_is_an_inequality_on_the_pitch(lattice):
    _, bs = lattice
    tight = ctf.resolvable(bs, D=800.0, fov_rad=np.deg2rad(2.0), n_px=1080)
    zoom = ctf.resolvable(bs, D=800.0, fov_rad=np.deg2rad(0.1), n_px=1080)
    assert tight.tolist() == [True, True, False]
    assert zoom.tolist() == [True, True, True]
    assert int(tight.sum()) < int(zoom.sum())


def test_magnification_carries_the_singularity():
    det = np.array([1.0, 0.5, -0.25])
    m = ctf.magnification(det)
    assert np.allclose(m, [1.0, 2.0, 4.0])
