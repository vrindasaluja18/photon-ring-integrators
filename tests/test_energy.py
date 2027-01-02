"""The redshift is a property of the metric, so these are exact values, not tolerances."""

import numpy as np
import pytest

from limence import energy as e


def test_far_away_nothing_is_lost():
    assert e.redshift_factor(1e6) > 0.99999
    assert abs(e.redshift_factor(np.inf) - 1.0) < 1e-15


def test_the_horizon_is_total():
    assert e.redshift_factor(2.0) == 0.0
    assert e.observed_flux(0.0) == 0.0


def test_the_photon_sphere_is_one_over_root_three():
    assert abs(e.redshift_factor(3.0) - 1.0 / np.sqrt(3.0)) < 1e-15
    assert abs(e.observed_flux(e.redshift_factor(3.0)) - 1.0 / 9.0) < 1e-15


def test_the_isco_keeps_two_thirds_of_the_flux():
    g = e.redshift_factor(6.0)
    assert abs(g - np.sqrt(2.0 / 3.0)) < 1e-15
    assert abs(e.observed_flux(g) - 4.0 / 9.0) < 1e-15


def test_flux_is_the_fourth_power_and_falls_faster_than_g():
    g = np.linspace(0.05, 1.0, 40)
    assert np.allclose(e.observed_flux(g), g ** 4)
    assert np.all(np.diff(e.observed_flux(g)) > 0.0)
    # at g = 0.5 the flux is 1/16: brightness is not a linear map of redshift
    assert abs(e.observed_flux(0.5) - 1.0 / 16.0) < 1e-15


def test_local_energy_is_the_inverse_of_the_redshift():
    for r in (2.5, 3.0, 6.0, 100.0):
        assert abs(e.local_energy(r) * e.redshift_factor(r) - 1.0) < 1e-15


def test_redshift_is_monotone_in_r():
    r = np.linspace(2.001, 50.0, 200)
    g = e.redshift_factor(r)
    assert np.all(np.diff(g) > 0.0)


def test_a_blackbody_cools_by_exactly_g():
    assert abs(e.temperature(3.0, 6000.0) - 6000.0 / np.sqrt(3.0)) < 1e-12


@pytest.mark.parametrize("bad", [0.0, 1.0, 2.0])
def test_inside_the_horizon_is_not_a_place_a_static_observer_stands(bad):
    assert e.redshift_factor(bad) == 0.0
