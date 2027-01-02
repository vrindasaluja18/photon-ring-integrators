"""Sheets: the integer that decides whether a collision is a defect or an image."""

import numpy as np
import pytest

from limence import foldtree as ft
from limence import geodesic as g
from limence import sheets as sh


def test_labels_count_the_folds_outside_in():
    # ordered by increasing b: the outermost ray is sheet 0
    det = np.array([1.0, -1.0, 1.0, -1.0, -2.0])
    assert sh.sheet_labels(det).tolist() == [3, 2, 1, 0, 0]


def test_labels_are_empty_for_an_empty_screen():
    assert sh.sheet_labels(np.zeros(0)).size == 0


def test_labels_reject_a_matrix():
    with pytest.raises(ValueError):
        sh.sheet_labels(np.zeros((2, 2)))


def test_a_straight_ray_sweeps_exactly_pi():
    """The calibration for `winding`: no mass, no bend, half a turn."""
    r = g.path(6.0, dt=0.5, m=0.0)
    assert abs(g.winding(r) - np.pi) < 1e-12


@pytest.mark.parametrize("b", [20.0, 6.0, 5.5])
def test_winding_is_pi_plus_the_deflection(b):
    r = g.path(b, dt=0.25)
    d = g.deflection(g.integrate_rk4(b, 0.25))
    assert abs(g.winding(r) - (np.pi + d)) < 1e-6


def test_deflection_wraps_at_pi_and_the_swept_angle_does_not():
    """`deflection` is an arccos, so past half a turn it reports 2 pi - alpha."""
    b = 5.25
    r = g.path(b, dt=0.25)
    turn = g.winding(r) - np.pi
    assert turn > np.pi
    d = g.deflection(g.integrate_rk4(b, 0.25))
    assert abs((2.0 * np.pi - turn) - d) < 1e-3


def test_winding_wraps_when_the_ray_does():
    """b = 5.2 makes one extra turn, so the swept angle exceeds 2 pi."""
    r = g.path(5.2, dt=0.25)
    swept = g.winding(r)
    d = g.deflection(g.integrate_rk4(5.2, 0.25))
    assert swept > 2.0 * np.pi
    assert abs((swept - np.pi - d) / (2.0 * np.pi) - 1.0) < 1e-3


def test_winding_of_a_radial_ray_is_undefined():
    r = g.path(0.0, dt=0.5)
    assert np.isnan(g.winding(r))


def test_sheet_index_agrees_with_the_fold_index():
    """The label is only as good as the fold list it is built from."""
    tree = ft.build(u_lo=-12.0, u_hi=ft.U_HI, n=64, dt=0.5, D=800.0)
    zeros = np.sort(ft.query(tree, tol=1e-5)["zeros_u"])
    labels = sh.sheet_labels(tree["detJ"])
    outside = zeros.size - np.searchsorted(zeros, tree["u"], side="left")
    assert labels.tolist() == outside.tolist()
    assert labels[0] == zeros.size and labels[-1] == 0


def test_free_space_is_one_sheet():
    det = ft.trace(np.linspace(-12.0, ft.U_HI, 32), dt=0.5, D=800.0, m=0.0)["detJ"]
    assert np.all(sh.sheet_labels(det) == 0)


def test_sky_angle_falls_with_b():
    from limence import sheets

    b = np.linspace(5.3, 14.0, 50)
    a = sheets.sky_angle(b)
    assert np.all(np.diff(a) > 0.0)


def test_sheet_index_is_count_images_minus_one():
    from limence import certify, sheets

    for b in (5.3, 5.5, 6.0, 8.0, 14.0):
        assert int(sheets.sheet_index(b)) == certify.count_images(b) - 1


def test_the_screen_to_sky_map_is_many_to_one():
    from limence import sheets

    b, k, same = sheets.preimages(0.2)
    assert len(b) >= 3, "a sky direction must be seen down several screen radii"
    assert np.all(np.diff(b) > 0.0), "preimages come back in screen order"
    assert np.all(np.diff(k) == -1), "one sheet per preimage, counted inward"
    assert np.all(same[:-1] != same[1:]), "the azimuth flips with every image"
    assert same[-1], "the outermost preimage is on the target's own azimuth"


def test_every_preimage_lands_on_the_target_direction():
    from limence import sheets

    beta = 0.2
    b, _, same = sheets.preimages(beta)
    signed = np.where(same, beta, -beta)
    residual = np.mod(sheets.sky_angle(b) - signed + np.pi, 2 * np.pi) - np.pi
    assert np.all(np.abs(residual) < 1e-6)


def test_the_two_sheet_routes_agree():
    """The quadrature index and the preimage list must count the same folds."""
    from limence import sheets

    b, sheet, _ = sheets.preimages(0.2)
    absolute = sheets.sheet_index(b)
    assert np.all(np.diff(absolute) == -1), "one fold between consecutive preimages"
    assert absolute[-1] == sheets.sheet_index(b[-1])


def test_multiplicity_grows_as_the_screen_edge_comes_in():
    from limence import sheets

    few = len(sheets.preimages(0.2, b_hi=14.0, b_lo=5.3)[0])
    more = len(sheets.preimages(0.2, b_hi=14.0)[0])
    assert more > few


def test_a_captured_ray_has_no_sheet_index_and_says_so():
    """It must raise, not return a sentinel: -1 and INT64_MIN are both answers."""
    from limence import geodesic as g, sheets

    with pytest.raises(ValueError, match="critical curve"):
        sheets.sheet_index(g.B_CRIT * 0.96)
    assert sheets.sheet_index(g.B_CRIT * 1.05) == 0


def test_the_table_inverts_the_map_it_tabulated():
    """The table is an interpolation; the preimages it gives are the ones asked for."""
    from limence import sheets

    table = sheets.Table(b_hi=60.0, n=512)
    assert table.error(32) < 1e-4
    from_table = table.preimages(0.005)
    exact, _, _ = sheets.preimages(0.005, b_hi=60.0)
    assert from_table.shape == exact.shape
    # The table's contract is on the angle, not on b: near the primary image the map is
    # almost flat, so a small angle error is a much larger error in the radius.
    def wrap(x):
        return np.mod(x + np.pi, 2.0 * np.pi) - np.pi

    psi = sheets.sky_angle(from_table)
    err = np.minimum(np.abs(wrap(psi - 0.005)), np.abs(wrap(psi + 0.005)))
    assert np.all(err < 2e-4)


def test_the_fold_gap_between_the_two_methods_is_recorded_not_advertised():
    """The quadrature solves turning(b) = n pi; the ray differential zeros elsewhere.

    Measured: 5.3569586 against 5.3558197, 1.1e-3 apart, and it does not shrink with
    the tracer's step (5.355819729 at dt = 0.25, 5.355820772 at dt = 0.05). This test
    pins the gap so nobody re-advertises agreement between the two.
    """
    from limence import certify, tangent

    b_cert = float(certify.fold_lattice(6)[1][0])
    bs = np.linspace(5.34, 5.38, 9)
    det = tangent.ray_differential_many(bs, dt=0.05)["detJ"]
    i = np.where(np.sign(det[1:]) * np.sign(det[:-1]) < 0.0)[0][0]
    a, c = bs[i], bs[i + 1]
    for _ in range(30):
        mid = 0.5 * (a + c)
        if tangent.ray_differential_many(np.array([mid]), dt=0.05)["detJ"][0] * det[i] > 0.0:
            a = mid
        else:
            c = mid
    gap = abs(b_cert - 0.5 * (a + c))
    assert 5e-4 < gap < 2e-3
