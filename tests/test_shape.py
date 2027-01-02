"""Mass properties must be exact before any comparison between representations
is worth making."""

import numpy as np
import pytest

from limence import shape as sh


def test_cube_inertia_is_ma2_over_6():
    V, F = sh.cube_mesh(1.0)
    p = sh.polyhedron_properties(V, F)
    assert abs(p["volume"] - 1.0) < 1e-12
    assert np.allclose(p["inertia_eig"], [1 / 6] * 3, atol=1e-12)
    assert np.allclose(p["com"], 0.0, atol=1e-12)


def test_box_1x2x3_inertia():
    """Catches any axis permutation in the second-moment formula."""
    a, b, c = 1.0, 2.0, 3.0
    V = np.array([[x, y, z] for x in (-a/2, a/2) for y in (-b/2, b/2) for z in (-c/2, c/2)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                  [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    p = sh.polyhedron_properties(V, F)
    m = a * b * c
    expect = np.sort([m * (b*b + c*c) / 12, m * (a*a + c*c) / 12, m * (a*a + b*b) / 12])
    assert np.allclose(p["inertia_eig"], expect, rtol=1e-12)


def test_cylinder_axial_inertia_is_the_smallest():
    V, F = sh.cylinder_mesh(0.5, 1.0)
    p = sh.polyhedron_properties(V, F)
    assert abs(p["volume"] - np.pi * 0.25) / (np.pi * 0.25) < 0.01
    assert p["inertia_eig"][0] < p["inertia_eig"][1]


def test_hull_orientation_is_fixed():
    """An unoriented triangle set makes the volume meaningless; this pins the fix."""
    V, _ = sh.cylinder_mesh()
    h = sh.hull_properties(V)
    assert abs(h["volume"] - 0.7832) < 1e-3


def test_convexifying_a_torus_fills_the_hole():
    V, _ = sh.torus_mesh()
    exact = sh.polyhedron_properties(V, sh.torus_mesh()[1])["volume"]
    hull = sh.hull_properties(V)["volume"]
    assert hull > 1.25 * exact


def test_min_volume_box_of_a_cube_is_the_cube():
    V, _ = sh.cube_mesh(1.0)
    o = sh.obb_properties(V)
    assert abs(o["volume"] - 1.0) < 1e-9
    assert np.allclose(np.sort(o["extent"]), 1.0, atol=1e-9)


@pytest.mark.parametrize("iso", [1.0, 2.0, 3.0])
def test_gaussian_scene_scale_is_the_free_parameter(iso):
    """The same scene at 1 and 3 sigma differs by 27x in volume: nothing in the
    reconstruction fixes physical scale, so it has to be calibrated."""
    V, _ = sh.cube_mesh(1.0)
    scene = sh.gaussian_scene(V, sigma_frac=0.1)
    pts = sh.sample_scene(scene, iso=iso, n_per=200)
    vol = sh.hull_properties(pts)["volume"]
    assert vol > 0.0
    if iso == 3.0:
        assert vol > 2.0 * sh.hull_properties(
            sh.sample_scene(scene, iso=1.0, n_per=200))["volume"]
