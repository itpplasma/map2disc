"""map2disc core module

This module contains the core modules to compute boundary conforming coordinates using boundary integral method facilitated by *pybie2d*.
"""

# === IMPORTS === #

from typing import Callable
import time
import logging

import numpy as np
from scipy.interpolate import griddata
from pybie2d.boundaries.global_smooth_boundary.global_smooth_boundary import (
    Global_Smooth_Boundary as GSB,
)
from pybie2d.grid import Grid
from pybie2d.point_set import PointSet
from pybie2d.kernels.high_level.laplace import (
    Laplace_Layer_Singular_Form,
    Laplace_Layer_Apply,
)
from pybie2d.boundaries.global_smooth_boundary.laplace_close_quad import (
    Compensated_Laplace_Apply,
)

from .types import Domain, Dipoles, Coordinates

# === CORE FUNCTIONS === #


def get_boundary(curve: Callable, N: int) -> GSB:
    """
    Construct a boundary object from the curve function with N points.

    Parameters
    ----------
    curve
        The curve function representing the boundary.
    N
        The number of points to sample along the curve.

    Returns
    -------
    A pybie2d global smooth boundary object. Note that the values of the curve parameter are accessible as `boundary.t`.

    Raises
    ------
    ValueError
        If the boundary curve is not 2π periodic.
    """
    if not np.allclose(curve(0), curve(2 * np.pi)):
        raise ValueError(f"boundary curve {curve!r} is not 2π periodic")
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    x, y = curve(t)
    if np.any(np.isclose(np.diff(x, append=x[0]) ** 2 + np.diff(y, append=y[0]), 0)):
        raise ValueError(f"boundary curve {curve!r} has zero derivative at some points")
    return GSB(x, y)


def winding_number(x: np.ndarray, y: np.ndarray, x0: float = 0.0, y0: float = 0.0) -> int:
    """
    Compute the winding number of a closed curve around a point.

    .. math::
        w = \\frac{1}{2\pi} \\sum_{i=1}^{N} \\text{atan2}(\\vec{r}_{i-1} \\times \\vec{r}_{i}, \\vec{r}_{i-1} \\cdot \\vec{r}_{i})

    where $\\vec{r}_i = (x_i - x_0, y_i - y_0)$.

    Parameters
    ----------
    x
        The array of x-coordinates of the curve.
    y
        The array of y-coordinates of the curve.
    x0 : optional
        The x-coordinate of the point.
    y0 : optional
        The y-coordinate of the point.

    Returns
    -------
    The winding number of the curve around the point. Positive for counterclockwise, negative for clockwise.

    Raises
    ------
    ValueError
        If the arrays are not 1D or have different sizes.
    RuntimeError
        If the winding number is not an integer, i.e. the computation is not accurate enough.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays")
    if x.size != y.size:
        raise ValueError("x and y must have the same size")
    x, y = x - x0, y - y0
    theta = 0
    for i in range(x.size):
        cross = x[i - 1] * y[i] - x[i] * y[i - 1]
        dot = x[i] * x[i - 1] + y[i] * y[i - 1]
        theta += np.arctan2(cross, dot)
    w = theta / (2 * np.pi)
    if not np.isclose(w, np.round(w)):
        raise RuntimeError("Winding number is not an integer")
    return int(np.round(w))


def get_bounding_box(boundary: GSB, border: float = 1.1) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the bounding box of a given boundary and a scaled bounding box around it.

    Parameters
    ----------
    boundary
        The boundary object containing x and y coordinates.
    border : optional
        The scaling factor for the border bounding box.

    Returns
    -------
    A tuple containing the bounding box and the scaled bounding box.
    """
    bbox = np.array(
        [
            [np.amin(boundary.x), np.amax(boundary.x)],
            [np.amin(boundary.y), np.amax(boundary.y)],
        ]
    )
    bbox_border = np.array([(line - line.mean()) * border + line.mean() for line in bbox])
    return bbox, bbox_border


def get_domain(boundary: GSB, Nx: int, Ny: int, border: float = 1.1) -> Domain:
    """
    Create a domain object based on the given boundary and grid parameters.

    Parameters
    ----------
    boundary
        The boundary object defining the domain boundary.
    Nx
        The number of grid points in the x-direction.
    Ny
        The number of grid points in the y-direction.
    border : optional
        The border factor to extend the bounding box.

    Returns
    -------
    Domain
        The created domain object.
    """
    bbox, bbox_border = get_bounding_box(boundary, border)
    grid = Grid(bbox[0, :], Nx, bbox[1, :], Ny)
    interior_mask, exterior_mask = boundary.find_interior_points(grid)
    interior = Grid(bbox[0, :], Nx, bbox[1, :], Ny, mask=grid.reshape(interior_mask))
    exterior = Grid(bbox[0, :], Nx, bbox[1, :], Ny, mask=grid.reshape(exterior_mask))
    # should use interior.mask & exterior.mask instead of interior_mask & exterior_mask
    return Domain(bbox, bbox_border, grid, interior, exterior, interior_mask, exterior_mask)


def solve_for_dipoles(boundary: GSB, transform: Callable = lambda t: t) -> Dipoles:
    """
    Solve the Laplace equation for the unit disk coordinates xi and eta.

    Parameters
    ----------
    boundary
        The boundary object representing the unit disk boundary.
    transform : optional
        The transformation function to apply to the boundary parametrization.
        $t \mapsto t'(t)$, $t,t' \in [0, 2\pi)$, monotonically increasing.
        Default is the identity.

    Returns
    -------
    A tuple containing the dipole charges for xi and eta at the boundary points.
    """
    DLP = Laplace_Layer_Singular_Form(boundary, ifdipole=True)
    A = -0.5 * np.eye(boundary.N) + DLP
    h_xi = np.cos(transform(boundary.t))
    h_eta = np.sin(transform(boundary.t))
    d_xi = np.linalg.solve(A, h_xi)
    d_eta = np.linalg.solve(A, h_eta)
    return Dipoles(d_xi, d_eta)


def evaluate_dipole(
    boundary: GSB,
    pointset: PointSet,
    dipole: np.ndarray,
    corrected_boundary: bool = True,
    flat_grid: bool = False,
    tolerance: float = 1e-10,
    distance: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # evaluate the solution at the grid points
    u, udx, udy = Laplace_Layer_Apply(boundary, pointset, dipstr=dipole, gradient=True)

    if corrected_boundary:
        if distance is None:
            distance = boundary.tolerance_to_distance(tolerance)
        # find grid points near the boundary
        boundary_mask = pointset.find_near_points(boundary, distance)
        if np.sum(boundary_mask) > 0:
            boundary_points = PointSet(pointset.x[boundary_mask], pointset.y[boundary_mask])
            # evaluate the solution at the boundary points
            u_bp, udx_bp, udy_bp = Compensated_Laplace_Apply(
                boundary, boundary_points, "i", dipole, do_DLP=True, gradient=True
            )
            # fix the naive solution
            u[boundary_mask] = u_bp.real
            udx[boundary_mask] = udx_bp.real
            udy[boundary_mask] = udy_bp.real
    if isinstance(pointset, Grid) and not flat_grid:
        U, Udx, Udy = (np.full_like(pointset.xg, np.nan) for _ in range(3))
        U[pointset.mask] = u
        Udx[pointset.mask] = udx
        Udy[pointset.mask] = udy
        return U, Udx, Udy
    return u, udx, udy


def evaluate_dipoles(
    boundary: GSB,
    dipoles: Dipoles | tuple[np.ndarray, np.ndarray],
    pointset: PointSet | tuple[np.ndarray, np.ndarray] | np.ndarray,
    **kwargs,
):
    if not isinstance(dipoles, Dipoles):
        dipoles = Dipoles(*dipoles)
    if isinstance(pointset, PointSet):
        pass
    elif isinstance(pointset, tuple):
        pointset = PointSet(*pointset)
    elif isinstance(pointset, np.ndarray) and issubclass(pointset.dtype.type, complex):
        pointset = PointSet(c=pointset)
    elif isinstance(pointset, np.ndarray) and pointset.shape[-1] == 2:
        pointset = PointSet(x=pointset[..., 0], y=pointset[..., 1])
    else:
        raise ValueError(f"pointset {pointset!r} is not understood")
    xi, xi_dx, xi_dy = evaluate_dipole(boundary, pointset, dipoles.xi, **kwargs)
    eta, eta_dx, eta_dy = evaluate_dipole(boundary, pointset, dipoles.eta, **kwargs)
    return Coordinates(xi, eta, xi_dx, xi_dy, eta_dx, eta_dy)


def solve_for_pointset(
    boundary: GSB,
    pointset: PointSet | tuple[np.ndarray, np.ndarray] | np.ndarray,
    bc_transform: Callable = lambda t: t,
    **kwargs,
):
    dipoles = solve_for_dipoles(boundary, bc_transform)
    return evaluate_dipoles(boundary, dipoles, pointset, **kwargs)


def inverse_interpolate(domain: Domain, source: Coordinates, target: Coordinates) -> np.ndarray:
    z = domain.interior.x + 1j * domain.interior.y
    xieta = np.stack(
        [
            source.xi.flatten()[domain.interior_mask],
            source.eta.flatten()[domain.interior_mask],
        ],
        axis=1,
    )
    z_guess = griddata(xieta, z, (target.xi.flatten(), target.eta.flatten()), method="nearest")
    return np.stack([z_guess.real, z_guess.imag], axis=1)


def inverse_newton(
    boundary: GSB,
    d_xi,
    d_eta,
    target: Coordinates,
    xy_guess,
    tolerance=1e-8,
    max_iteration=100,
    log=True,
):
    """This function refines the solution by finding the roots of the dipole expansion using Newton-Raphson.

    It uses a targeted algorithm with numpy arrays and masking instead of the default scipy implementation.
    """
    # target (Coordinates) -> (n, 2, 1) array of (xi, eta)
    target = np.stack([target.xi.flatten(), target.eta.flatten()], axis=1).reshape((-1, 2, 1))
    # solution (n, 2) array of (x, y)
    xy = xy_guess.copy()
    # selection of active points - not converged yet
    active = np.ones(xy.shape[0], dtype=bool)

    for i in range(max_iteration):
        t0 = time.time()
        # --- evaluation ---
        pointset = PointSet(x=xy[active, 0], y=xy[active, 1])
        xi, xi_dx, xi_dy = evaluate_dipole(boundary, pointset, d_xi)
        eta, eta_dx, eta_dy = evaluate_dipole(boundary, pointset, d_eta)
        xieta = np.stack([xi, eta], axis=1).reshape((-1, 2, 1)) - target[active, ...]
        jac = np.stack([np.stack([xi_dx, xi_dy], 1), np.stack([eta_dx, eta_dy], 1)], 1)
        # --- newton-raphson step --- #
        xy[active, :] = xy[active, :] - np.linalg.solve(jac, xieta).squeeze()
        # --- logging --- #
        if log:
            t2 = time.time()
            max, med = (
                np.amax(np.abs(xieta), axis=0).squeeze(),
                np.median(np.abs(xieta), axis=0).squeeze(),
            )
            logging.info(
                f"iteration {i:4d}: {active.sum():5d} points, max {max[0]:.1e} {max[1]:.1e}, median {med[0]:.1e} {med[1]:.1e}, {(t2 - t0) * 1e3:4.0f} ms"
            )
        # --- convergence --- #
        active[active] = (np.abs(xieta[:, 0, 0]) > tolerance) | (
            np.abs(xieta[:, 1, 0]) > tolerance
        )
        if not active.any():
            break
    else:
        logging.warning(f"Newton-Raphson did not converge in {max_iteration} iterations")
    return xy
