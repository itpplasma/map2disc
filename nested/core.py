"""Nested: core module

This module contains the core modules to compute boundary conforming coordinates using boundary integral method facilitated by *pybie2d*.
"""

# === IMPORTS === #

import numpy as np
from typing import TypeVar

import pybie2d
from pybie2d.boundaries.global_smooth_boundary.global_smooth_boundary import Global_Smooth_Boundary as GSB
from pybie2d.grid import Grid
from pybie2d.point_set import PointSet
from pybie2d.kernels.high_level.laplace import Laplace_Layer_Singular_Form, Laplace_Layer_Apply
from pybie2d.boundaries.global_smooth_boundary.laplace_close_quad import Compensated_Laplace_Apply


# === FUNCTIONS === #


def init_boundary(curve, N: int):
    if not np.allclose(curve(0), curve(2 * np.pi)):
        raise ValueError(f"boundary curve {curve!r} is not 2π periodic")
    tau = np.linspace(0, 2 * np.pi, N, endpoint=False)
    return GSB(*curve(tau)), tau


def get_bounding_box(boundary: GSB, border=1.1):
    bbox = np.array([[np.amin(boundary.x), np.amax(boundary.x)], [np.amin(boundary.y), np.amax(boundary.y)]])
    bbox_border = np.array([(line - line.mean()) * border + line.mean() for line in bbox])
    return bbox, bbox_border


def dipole_to_grid(boundary, grid: Grid, dipole: np.ndarray, corrected_boundary=True, reduced=False):
    # evaluate the solution at the grid points
    u, udx, udy = Laplace_Layer_Apply(boundary, grid, dipstr=dipole, gradient=True)

    if corrected_boundary:
        MAGIC = 5.7
        # find grid points near the boundary
        boundary_mask = grid.find_near_points(boundary, boundary.max_h * 5.7)
        boundary_points = PointSet(grid.x[boundary_mask], grid.y[boundary_mask])
        # evaluate the solution at the boundary points
        u_bp, udx_bp, udy_bp = Compensated_Laplace_Apply(boundary, boundary_points, 'i', dipole, do_DLP=True, gradient=True)
        # fix the naive solution
        u[boundary_mask] = u_bp.real
        udx[boundary_mask] = udx_bp.real
        udy[boundary_mask] = udy_bp.real
    if reduced:
        return u, udx, udy
    U, Udx, Udy = (np.full_like(grid.xg, np.nan) for _ in range(3))
    U[grid.mask] = u
    Udx[grid.mask] = udx
    Udy[grid.mask] = udy
    return U, Udx, Udy


# === PLOTTING === #


def contour_theta(grid, theta, ax=None, levels=12, colors="C0", **kwargs):
    """Plot contourlines of the theta angle with matplotlib.
    
    Plots the contourlines twice with a shift to avoid the discontinuity at 0.
    """
    # --- parse arguments --- #
    if isinstance(levels, int):
        levels = np.linspace(0, 2 * np.pi, levels, endpoint=False)
    kwargs = dict(levels=levels, colors=colors) | kwargs
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.gca()
    
    # --- modify theta --- #
    theta = theta % (2 * np.pi)
    delta = np.pi / levels.size
    # shift theta to be within [-delta, 2 * pi - delta]
    theta = (theta + delta) % (2 * np.pi) - delta
    theta_neg = theta.copy()
    theta_neg[theta > delta] = np.nan
    theta_pos = theta.copy()
    theta_pos[theta < delta] = np.nan
    
    # --- plot --- #
    ax.contour(grid.xg, grid.yg, theta_pos, **kwargs)
    ax.contour(grid.xg, grid.yg, theta_neg, **kwargs)


# ToDo create function
func = fourier_curve(**s_shape_fcs)
boundary, tau = init_boundary(func, 500)
bbox, bbox_border = get_bounding_box(boundary)
Nx, Ny = 1000, 1000
grid = Grid(bbox[0, :], Nx, bbox[1, :], Ny)
interior_mask, exterior_mask = boundary.find_interior_points(grid)
interior = Grid(bbox[0, :], Nx, bbox[1, :], Ny, mask=grid.reshape(interior_mask))
DLP = Laplace_Layer_Singular_Form(boundary, ifdipole=True)
A = -0.5*np.eye(boundary.N) + DLP
h_xi = np.cos(tau)
h_eta = np.sin(tau)
d_xi = np.linalg.solve(A, h_xi)
d_eta = np.linalg.solve(A, h_eta)
xi, xi_dx, xi_dy = dipole_to_grid(boundary, interior, d_xi, True)
eta, eta_dx, eta_dy = dipole_to_grid(boundary, interior, d_eta, True)