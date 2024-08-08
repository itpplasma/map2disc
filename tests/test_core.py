"""Functional tests for map2disc."""

import numpy as np
import pytest

from map2disc import core, utils

# === FIXTURES === #


@pytest.fixture(scope="module")
def curve():
    """Return a default curve function."""
    return utils.fourier_curve(**utils.FOURIER_SHAPES["wide_bean"])


@pytest.fixture(scope="module")
def boundary(curve):
    return core.get_boundary(curve, 100)


# === TESTS === #


def test_get_boundary(curve):
    boundary = core.get_boundary(curve, 100)
    dt = np.diff(boundary.t)
    assert boundary.N == 100
    assert np.allclose(boundary.x, curve(boundary.t)[0])
    assert np.allclose(boundary.y, curve(boundary.t)[1])
    assert np.allclose(np.amax(dt), np.amin(dt))
    assert np.allclose(2 * np.pi + boundary.t[0] - boundary.t[-1], np.amax(dt))


def test_get_boundary_open(curve):
    curve_open = lambda t: curve(t * 0.9)
    with pytest.raises(ValueError):
        core.get_boundary(curve_open, 100)


def test_get_boundary_zero_derivative():
    from scipy.interpolate import interp1d

    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    points = np.concatenate([points, points[0:1]])
    curve_duplicate = interp1d(np.linspace(0, 2 * np.pi, points.shape[0]), points.T)
    with pytest.raises(ValueError):
        core.get_boundary(curve_duplicate, 100)


def test_winding_number(boundary):
    assert core.winding_number(boundary.x, boundary.y, 0.5, 0.0) == 1
    assert core.winding_number(boundary.x[::-1], boundary.y[::-1], 0.5, 0.0) == -1


def test_bounding_box(boundary):
    bbox, bbox_border = core.get_bounding_box(boundary)
    assert np.allclose(np.amin(boundary.x), bbox[0, 0])
    assert np.allclose(np.amax(boundary.x), bbox[0, 1])
    assert np.allclose(np.amin(boundary.y), bbox[1, 0])
    assert np.allclose(np.amax(boundary.y), bbox[1, 1])
    assert bbox_border.shape == bbox.shape
    assert bbox_border[0, 0] < bbox[0, 0]
    assert bbox_border[0, 1] > bbox[0, 1]
    assert bbox_border[1, 0] < bbox[1, 0]
    assert bbox_border[1, 1] > bbox[1, 1]


def test_get_domain(boundary):
    domain = core.get_domain(boundary, 200, 200)
    bbox, bbox_border, grid, interior, exterior, interior_mask, exterior_mask = domain
    assert domain.grid.Nx == 200
    assert domain.grid.Ny == 200
    assert interior_mask.sum() + exterior_mask.sum() == 200 * 200
    assert np.allclose(interior_mask, interior.mask.flatten())
