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


@pytest.fixture
def BCM(curve):
    """Return a default instance of BoundaryConformingMapping."""
    return BoundaryConformingMapping(curve, 2)


# === Tests === #


def test_properties(curve):
    M, Nt, Ng = 5, 100, (200, 300)
    map = BoundaryConformingMapping(curve, M, Nt, Ng)
    assert map.curve == curve
    assert map.M == M
    assert map.Nt == Nt
    assert map.Ng[0] == Ng[0] and map.Ng[1] == Ng[1]
