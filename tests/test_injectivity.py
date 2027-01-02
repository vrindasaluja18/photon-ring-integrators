"""The audit must be a calibration, not an opinion: no lens, no collisions."""

import numpy as np

from limence import geodesic as g
from limence import injectivity as inj


def test_free_space_has_no_extra_images():
    """Below one pixel per texel, an unlensed camera is a bijection."""
    r = inj.audit(n=80, dt=1.0, mode="linear", m=0.0)
    fine = r["texels"] < 1e-5
    assert r["far_collisions"][fine].max() == 0
    assert r["max_multiplicity"][fine].max() == 1


def test_free_space_calibration_is_a_step():
    """No lens: collisions start exactly when a texel exceeds one pixel."""
    r = inj.audit(n=80, dt=1.0, mode="linear", m=0.0)
    assert r["resolved_fraction"][0] == 1.0
    assert r["resolved_fraction"][-1] == 0.0


def test_the_lens_does_not_resolve_worse_than_free_space():
    flat = inj.audit(n=80, dt=1.0, mode="linear", m=0.0)
    lens = inj.audit(n=80, dt=1.0, mode="linear", m=1.0)
    assert lens["resolved_fraction"][-1] > flat["resolved_fraction"][-1]


def test_multiple_images_merge_only_when_the_source_is_blurred():
    r = inj.audit(n=120, dt=0.5, mode="log", m=1.0)
    assert r["far_collisions"][0] == 0   # sharp source: the sheets stay distinct
    assert r["far_collisions"][-1] > 0   # blurred source: they merge


def test_sample_b_modes():
    lin = inj.sample_b(5, mode="linear")
    log = inj.sample_b(5, mode="log")
    assert lin[0] > g.B_CRIT and log[0] > g.B_CRIT
    assert np.isclose(lin[1] - lin[0], lin[2] - lin[1])
    assert (log[1] - log[0]) < (log[2] - log[1])
