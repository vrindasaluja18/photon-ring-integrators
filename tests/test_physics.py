"""Physics assertions: the repo is only worth anything if these hold."""

import numpy as np
import pytest

from limence import geodesic as g


def test_photon_sphere_and_critical_impact_parameter_constants():
    assert g.R_HORIZON == 2.0
    assert g.R_PHOTON == 3.0
    assert abs(g.B_CRIT - 3.0 * np.sqrt(3.0)) < 1e-12


def test_weak_field_deflection_is_four_m_over_b():
    """alpha ~ 4M/b for b >> M, within the next-order correction."""
    # b = 5000 and D = 20000 keep both the 2nd-order term (15*pi/4 * (M/b)^2)
    # and the finite-start correction (O(M/D)) below 0.2% of the answer.
    b, D = 5000.0, 20000.0
    a = g.deflection(g.integrate_reference(b, D=D))
    assert abs(a - 4.0 / b) / (4.0 / b) < 2e-3


def test_rk4_reproduces_the_reference_deflection():
    ref = g.deflection(g.integrate_reference(6.0))
    assert abs(g.deflection(g.integrate_rk4(6.0, 0.25)) - ref) < 1e-5


def test_rk4_is_fourth_order():
    ref = g.deflection(g.integrate_reference(6.0))
    e1 = abs(g.deflection(g.integrate_rk4(6.0, 1.0)) - ref)
    e2 = abs(g.deflection(g.integrate_rk4(6.0, 0.5)) - ref)
    assert 3.5 < np.log2(e1 / e2) < 4.5


def test_yoshida_is_fourth_order():
    ref = g.deflection(g.integrate_reference(6.0))
    e1 = abs(g.deflection(g.integrate_yoshida(6.0, 1.0)) - ref)
    e2 = abs(g.deflection(g.integrate_yoshida(6.0, 0.5)) - ref)
    assert 3.0 < np.log2(e1 / e2) < 4.6


def test_symplectic_integrators_conserve_energy_to_roundoff():
    for fn in (g.integrate_verlet, g.integrate_yoshida):
        r = fn(6.0, 1.0)
        _, e0 = g.conserved(*g.initial_conditions(6.0))
        assert abs(r["E"] - e0) < 1e-10


def test_rk4_does_not_conserve_energy_to_roundoff():
    r = g.integrate_rk4(6.0, 1.0)
    _, e0 = g.conserved(*g.initial_conditions(6.0))
    assert abs(r["E"] - e0) > 1e-8


def test_shadow_edge_matches_three_root_three():
    bc = g.critical_impact_parameter(g.integrate_rk4, 0.25, tol=1e-3)
    assert abs(bc - g.B_CRIT) / g.B_CRIT < 1e-3


def test_rays_inside_and_outside_the_shadow_edge_are_classified_correctly():
    assert g.integrate_rk4(0.9 * g.B_CRIT, 0.25)["status"] == "captured"
    assert g.integrate_rk4(1.1 * g.B_CRIT, 0.25)["status"] == "escaped"


@pytest.mark.parametrize("method", ["rk4", "verlet"])
def test_liouville_volume_is_one(method):
    assert abs(g.phase_space_volume(method, 20.0, 0.5) - 1.0) < 1e-6
