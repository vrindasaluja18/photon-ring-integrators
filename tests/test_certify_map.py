"""The domain-independent certificates, tested on functions with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from limence import certify_map as cm


def test_critical_points_finds_known_turning_points():
    # sin has critical points at pi/2 + k pi on [0, 3 pi]
    roots = cm.critical_points(np.cos, 0.0, 3 * np.pi, n=2001)
    assert len(roots) == 3
    assert np.allclose(roots, [np.pi / 2, 3 * np.pi / 2, 5 * np.pi / 2], atol=1e-9)


def test_branch_count_on_a_monotone_map_is_one():
    assert cm.branch_count(lambda x: 2.0 * x, 1.0, [], 0.0, 1.0) == 1
    assert cm.branch_count(lambda x: 2.0 * x, 5.0, [], 0.0, 1.0) == 0


def test_branch_count_counts_preimages_not_crossings():
    # x^2 on [-1, 1] has two preimages of 0.5, one of 1.5
    g = lambda x: x * x
    crits = cm.critical_points(lambda x: 2.0 * x, -1.0, 1.0)
    assert cm.branch_count(g, 0.5, crits, -1.0, 1.0) == 2
    assert cm.branch_count(g, 1.5, crits, -1.0, 1.0) == 0


@pytest.mark.parametrize("power", [1, 2, 3])
def test_local_order_recovers_the_exponent(power):
    assert cm.local_order(lambda x: x**power, 0.0, span=1e-3) == pytest.approx(power, abs=0.02)


def test_observability_is_an_inequality():
    visible, margin = cm.observability(0.05, 0.01)
    assert visible and margin == pytest.approx(5.0)
    visible, margin = cm.observability(0.005, 0.01)
    assert not visible and margin == pytest.approx(0.5)


def test_a_critical_value_has_one_preimage_not_two():
    """At a fold the two branches share a preimage, so the count is one, not two."""
    from limence import certify_map as cm

    crits = np.array([0.0])
    assert cm.branch_count(lambda x: x * x, 0.0, crits, -1.0, 1.0) == 1
    assert cm.branch_count(lambda x: x * x, 0.25, crits, -1.0, 1.0) == 2
    assert cm.branch_count(np.sin, 1.0, np.array([np.pi / 2]), 0.0, np.pi) == 1
