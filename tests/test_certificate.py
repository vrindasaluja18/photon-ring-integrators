"""The certificate data structure: invariants, not vibes."""

import numpy as np
import pytest

from limence import certificate as C


def parabola():
    return C.Map(lambda p: p[:, 0] ** 2, lo=-1.0, hi=1.0, name="parabola")


def monotone():
    return C.Map(lambda p: 2.0 * p[:, 0], lo=-1.0, hi=1.0, name="monotone")


def test_a_monotone_map_has_one_sheet_and_one_image():
    cert = C.certify_sweep(monotone(), np.linspace(-1, 1, 11), value=0.5)
    assert np.all(cert.sheet == 0)
    assert np.all(cert.count == 1)
    assert cert.folds.size == 0
    assert C.audit(cert).multi_valued_fraction == 0.0


def test_a_parabola_has_one_fold_and_two_images():
    cert = C.certify_sweep(parabola(), np.linspace(-1, 1, 11), value=0.25)
    assert len(cert.folds) == 1
    assert cert.folds[0] == pytest.approx(0.0, abs=1e-12)
    # at the fold itself the map is not locally invertible, so the count is refused
    fold_row = int(np.argmin(np.abs(cert.x)))
    assert cert.count[fold_row] == -1
    resolved = cert.count != -1
    assert np.all(cert.count[resolved] == 2)
    assert np.all(cert.sheet[resolved & (cert.x < 0)] == 0)
    assert np.all(cert.sheet[resolved & (cert.x > 0)] == 1)


def test_the_sheet_is_the_number_of_folds_before_the_row():
    cert = C.certify_sweep(parabola(), np.linspace(-1, 1, 11))
    folds = cert.folds
    expected = [int(np.sum(folds < x)) for x in cert.x]
    assert list(cert.sheet) == expected


def test_an_unanswerable_count_is_minus_one_and_never_zero():
    cert = C.certify_sweep(parabola(), np.linspace(-1, 1, 11))
    assert np.all(cert.count == -1)
    assert C.audit(cert).n_count_unresolved == 11


def test_an_undefined_point_is_not_certified():
    m = C.Map(lambda p: np.sqrt(p[:, 0]), lo=-1.0, hi=1.0, name="root")
    cert = C.certify_sweep(m, np.linspace(-1, 1, 11))
    undefined = cert.status == C.STATUS_UNDEFINED
    # five negative samples, plus x = 0 where the central difference straddles the
    # branch point and the derivative does not exist
    assert undefined.sum() == 6
    assert np.all(cert.sheet[undefined] == -1)
    assert np.all(cert.det_j[undefined] == 0.0)


def test_the_blindness_inequality_flags_the_fold():
    cert = C.certify_sweep(parabola(), np.linspace(-1, 1, 11), pitch=0.1)
    assert cert.blind.sum() == 1
    assert cert.blind[np.argmin(np.abs(cert.x))]


def test_the_jacobian_agrees_with_an_analytic_derivative():
    m = C.Map(lambda p: np.sin(3.0 * p[:, 0]), lo=-1.0, hi=1.0,
              jac=lambda p: 3.0 * np.cos(3.0 * p[:, 0]))
    xs = np.linspace(-1, 1, 21)
    numeric = C.jacobian(C.Map(m.f, m.lo, m.hi), xs)
    exact = C.jacobian(m, xs)
    assert np.allclose(numeric, exact, atol=1e-6)


def test_a_rank_deficient_map_is_singular_not_merely_folded():
    # image = a * cos(theta) with theta fixed: the parameter a cannot be recovered
    # from a constant image, so det J is zero everywhere along the sweep.
    m = C.Map(lambda p: 0.0 * p[:, 0], lo=0.0, hi=1.0, name="flat")
    cert = C.certify_sweep(m, np.linspace(0, 1, 9))
    assert cert.singular.all()
    assert len(cert.folds) == 0
    assert C.audit(cert).n_singular == 9


def test_a_two_dimensional_rotation_preserves_area():
    def rot(p):
        t = 0.7
        return np.column_stack([np.cos(t) * p[:, 0] - np.sin(t) * p[:, 1],
                                np.sin(t) * p[:, 0] + np.cos(t) * p[:, 1]])

    m = C.Map(rot, lo=-1.0, hi=1.0, dim=2)
    pts = np.array([[0.0, 0.0], [0.3, -0.2], [0.9, 0.5]])
    det = C.jacobian(m, pts)
    assert np.allclose(det, 1.0, atol=1e-9)


def test_a_degenerate_two_dimensional_map_has_zero_determinant():
    m = C.Map(lambda p: np.column_stack([p[:, 0], p[:, 0]]), lo=-1.0, hi=1.0, dim=2)
    assert np.allclose(C.jacobian(m, np.array([[0.2, 0.4], [0.7, -0.1]])), 0.0, atol=1e-9)


def test_the_certificate_refuses_a_count_of_zero():
    with pytest.raises(ValueError):
        C.Certificate(x=np.zeros(2), det_j=np.ones(2), sheet=np.zeros(2, int),
                      count=np.array([0, 1]), margin=np.full(2, np.nan),
                      status=np.zeros(2, np.int8))


def test_the_certificate_refuses_a_sheet_on_an_undefined_row():
    with pytest.raises(ValueError):
        C.Certificate(x=np.zeros(1), det_j=np.zeros(1), sheet=np.array([3]),
                      count=np.array([-1]), margin=np.full(1, np.nan),
                      status=np.array([C.STATUS_UNDEFINED], np.int8))
