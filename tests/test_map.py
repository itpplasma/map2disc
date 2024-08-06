"""Tests for the `bcm` module of map2disc."""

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


@pytest.fixture()
def bcm(curve):
    bcm = BoundaryConformingMapping(curve, 5)
    bcm.solve()
    return bcm


# === Tests === #


def test_properties(curve):
    M, Nt, Ng = 5, 100, (200, 300)
    bcm = BoundaryConformingMapping(curve, M, Nt, Ng)
    assert bcm.curve == curve
    assert bcm.M == M
    assert bcm.Nt == Nt
    assert bcm.Ng[0] == Ng[0] and bcm.Ng[1] == Ng[1]


def test_curve_orientation(curve):
    bcm = BoundaryConformingMapping(curve, 5)
    curve_rev = lambda t: curve(2 * np.pi - t)
    bcm_rev = BoundaryConformingMapping(curve_rev, 5)
    assert np.allclose(bcm.boundary.x, bcm_rev.boundary.x) and np.allclose(
        bcm.boundary.y, bcm_rev.boundary.y
    )


@pytest.mark.parametrize("method", ["interpolate", "project"])
@pytest.mark.parametrize("basecls", ["fast", "scipy", "sympy"])
def test_solve_noerrors(curve, method, basecls):
    bcm = BoundaryConformingMapping(curve, 5, ZernikeBase=basecls)
    bcm.solve(method)


def test_eval_Jac_grad(bcm):
    def det(Df):
        return Df[0, 0] * Df[1, 1] - Df[0, 1] * Df[1, 0]

    r, t = np.linspace(0, 1, 21), np.linspace(0, 2 * np.pi, 20, endpoint=False)
    Df_1d = bcm.eval_grad_rt_1d(r, t)
    Jac_1d = bcm.eval_Jac_rt_1d(r, t)
    assert np.allclose(det(Df_1d), Jac_1d)

    rr, tt = np.meshgrid(r, t, indexing="ij")
    Df_rt = bcm.eval_grad_rt(rr, tt)
    Jac_rt = bcm.eval_Jac_rt(rr, tt)
    assert np.allclose(det(Df_rt), Jac_rt)
    assert np.allclose(Df_rt, Df_1d)
    assert np.allclose(Jac_rt, Jac_1d)

    xx, yy = rr * np.cos(tt), rr * np.sin(tt)
    Df_xy = bcm.eval_grad_xy(xx, yy)
    Jac_xy = bcm.eval_Jac_xy(xx, yy)
    assert np.allclose(det(Df_xy), Jac_xy)
    assert np.allclose(Df_xy, Df_rt)
    assert np.allclose(Jac_xy, Jac_rt)
