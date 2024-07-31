"""Tests for the `map` module of map2disc."""

import pytest
import numpy as np

from map2disc.map import BoundaryConformingMapping


# === Fixtures === #


@pytest.fixture
def curve():
    """Return a default curve function."""

    def curve(t):
        """Wide bean curve."""
        x = np.cos(t) + np.cos(2 * t)
        y = 4 * np.sin(t) + 0.3 * np.sin(2 * t)
        return x, y

    return curve


# === Tests === #


def test_properties(curve):
    M, Nt, Ng = 5, 100, (200, 300)
    map = BoundaryConformingMapping(curve, M, Nt, Ng)
    assert map.curve == curve
    assert map.M == M
    assert map.Nt == Nt
    assert map.Ng[0] == Ng[0] and map.Ng[1] == Ng[1]


def test_curve_orientation(curve):
    map = BoundaryConformingMapping(curve, 5)
    curve_rev = lambda t: curve(2 * np.pi - t)
    map_rev = BoundaryConformingMapping(curve_rev, 5)
    assert np.allclose(map.boundary.x, map_rev.boundary.x) and np.allclose(
        map.boundary.y, map_rev.boundary.y
    )


@pytest.mark.parametrize("method", ["interpolate", "project"])
@pytest.mark.parametrize("basecls", ["fast", "scipy", "sympy"])
def test_solve_noerrors(curve, method, basecls):
    bcm = BoundaryConformingMapping(curve, 5, ZernikeBase=basecls)
    bcm.solve(method)
