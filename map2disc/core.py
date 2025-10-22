"""map2disc core module

This module contains the core modules to compute boundary conforming coordinates using boundary integral method facilitated by *pybie2d*.
"""

# === IMPORTS === #

from typing import Callable, Literal
import time
import logging

import numpy as np
from scipy.interpolate import griddata, make_interp_spline
from pybie2d.boundaries.collection import BoundaryCollection
from pybie2d.boundaries.global_smooth_boundary.global_smooth_boundary import (
    Global_Smooth_Boundary as GSB,
)
from pybie2d.grid import Grid
from pybie2d.point_set import PointSet
from pybie2d.solvers.laplace_dirichlet import LaplaceDirichletSolver, Laplace_Layer_Apply
from pybie2d.kernels.high_level.laplace import (
    Laplace_Layer_Singular_Form,
)
from pybie2d.boundaries.global_smooth_boundary.laplace_close_quad import (
    Compensated_Laplace_Apply,
)

from map2disc.types import Domain, Dipoles, Coordinates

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


def get_boundary_from_points(
    points: np.ndarray, samples: None | int = None, shift: float = 0
) -> GSB:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be a 2D array with shape (N, 2)")

    if np.allclose(points[0, :], points[-1, :]):
        points = points[:-1, :]

    points = np.roll(points, -shift, axis=0)
    points = np.append(points, points[:1, :], axis=0)

    theta_interp = np.linspace(0, 2 * np.pi, points.shape[0])
    spline = make_interp_spline(theta_interp, points, k=5, bc_type="periodic")

    if samples is None:
        samples = points.shape[0]
    theta_samples = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    boundary = GSB(*spline(theta_samples - shift).T)
    return boundary


def get_boundary_collection(outer: GSB, inner: GSB | None = None) -> BoundaryCollection:
    boundaries = BoundaryCollection()
    if inner is not None:
        boundaries.add([outer, inner], ["i", "e"])
    else:
        boundaries.add([outer], ["i"])
    boundaries.amass_information()
    return boundaries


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


def get_bounding_box(
    boundary: GSB | BoundaryCollection, border: float = 1.1
) -> tuple[np.ndarray, np.ndarray]:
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


def get_domain(
    boundary: GSB | BoundaryCollection, Nx: int, Ny: int, border: float = 1.1
) -> Domain:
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
    if isinstance(boundary, GSB):
        interior_mask, exterior_mask = boundary.find_interior_points(grid)
    elif isinstance(boundary, BoundaryCollection):
        mask = np.full(Nx * Ny, True)
        for s, b in zip(boundary.sides, boundary.boundaries):
            interior_mask, exterior_mask = b.find_interior_points(grid)
            if s == "i":  # interior problem
                mask = mask & interior_mask
            elif s == "e":  # exterior problem
                mask = mask & exterior_mask
            else:
                raise ValueError(f"unknown side of boundary {s!r}")
        interior_mask = mask
        exterior_mask = ~mask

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


def solve_for_dipoles_ring(boundaries: BoundaryCollection, radius: float = 0.5) -> Dipoles:
    if not (0 < radius < 1):
        raise ValueError("radius must be between 0 and 1")
    if boundaries.n_boundaries != 2:
        raise ValueError("boundaries must contain exactly two boundaries for ring domain")
    outer, inner = boundaries.boundaries
    if boundaries.sides == ["i", "e"]:
        outer, inner = boundaries.boundaries
    elif boundaries.sides == ["e", "i"]:
        inner, outer = boundaries.boundaries
    else:
        raise ValueError(
            f"boundaries sides must be ['i', 'e'] or ['e', 'i'], got {boundaries.sides!r}"
        )

    h_xi_i = np.cos(inner.t)
    h_et_i = np.sin(inner.t)
    h_xi_o = np.cos(outer.t)
    h_et_o = np.sin(outer.t)
    h_xi = np.concatenate([h_xi_o, radius * h_xi_i])
    h_et = np.concatenate([h_et_o, radius * h_et_i])

    solver = LaplaceDirichletSolver(boundaries, solve_type="formed", check_close=True)
    d_xi = solver.solve(h_xi)
    d_et = solver.solve(h_et)
    return Dipoles(d_xi, d_et)


def evaluate_dipole(
    boundaries: GSB | BoundaryCollection,
    target: PointSet,
    dipole: np.ndarray,
    gradient=False,
    correct_close_points: bool | Literal["e", "i"] = True,
    tolerance: float = 1e-8,
    distance: float | None = None,
):
    # see Evaluate_Tau or map2disc.core.evaluate_dipole
    # there was a problem/bug with the Evaluate_Tau function from pybie2d and evaluate_dipole from map2disc cannot handle multiple boundaries

    # single boundary: assume interior problem
    if isinstance(boundaries, GSB):
        boundaries = get_boundary_collection(outer=boundaries)

    # evaluate the solution at the target points
    # use both double and single layer potential
    charge = dipole * boundaries.SLP_vector
    evals = Laplace_Layer_Apply(
        boundaries, target, charge=charge, dipstr=dipole, gradient=gradient
    )

    # correct the solution at points close to the boundary (singular integrals)
    if correct_close_points:
        for b, (boundary, side) in enumerate(zip(boundaries.boundaries, boundaries.sides)):
            if isinstance(correct_close_points, str) and side != correct_close_points:
                continue
            if distance is None:
                distance = boundary.tolerance_to_distance(tolerance)

            # find target points near the boundary
            close_mask = target.find_near_points(boundary, distance)
            logging.info(f"boundary {b} {side}: N_close = {close_mask.sum()} / {target.x.size}")
            if np.sum(close_mask) == 0:
                continue
            close_target = PointSet(target.x[close_mask], target.y[close_mask])

            # evaluate the corrected solution at the boundary points
            boundary.add_module("Laplace_Close_Quad")

            # extract dipole strength for the current boundary
            dipole_single = dipole[slice(*boundaries.get_inds(b))]
            # for the inner boundaries (exterior Laplace problem) we need both SLP and DLP
            # BUT not when doing corrections???
            do_SLP = False
            charge_single = None

            evals_single = Laplace_Layer_Apply(
                boundary,
                close_target,
                charge=charge_single,
                dipstr=dipole_single,
                gradient=gradient,
            )
            corrected = Compensated_Laplace_Apply(
                boundary,
                close_target,
                side,
                dipole_single,
                do_DLP=True,
                do_SLP=do_SLP,
                gradient=gradient,
            )
            if gradient:
                for i in range(3):
                    evals[i][close_mask] += corrected[i] - evals_single[i]
            else:
                evals[close_mask] += corrected - evals_single

    # reshape the output to match the target
    if isinstance(target, Grid):
        if gradient:
            f, dfdx, dfdy = (np.full(target.shape, np.nan) for _ in range(3))
            f[target.mask], dfdx[target.mask], dfdy[target.mask] = evals
            return f, dfdx, dfdy
        else:
            f = np.full(target.shape, np.nan)
            f[target.mask] = evals
            return f
    else:
        return evals


def evaluate_dipoles(
    boundary: GSB | BoundaryCollection,
    dipoles: Dipoles | tuple[np.ndarray, np.ndarray],
    pointset: PointSet | tuple[np.ndarray, np.ndarray] | np.ndarray,
    gradient: bool = True,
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

    xi = evaluate_dipole(boundary, pointset, dipoles.xi, gradient=gradient, **kwargs)
    eta = evaluate_dipole(boundary, pointset, dipoles.eta, gradient=gradient, **kwargs)
    if gradient:
        xi, xi_dx, xi_dy = xi
        eta, eta_dx, eta_dy = eta
        return Coordinates(xi, eta, xi_dx, xi_dy, eta_dx, eta_dy)
    else:
        return Coordinates(xi, eta)


def solve_for_pointset(
    boundary: GSB,
    pointset: PointSet | tuple[np.ndarray, np.ndarray] | np.ndarray,
    bc_transform: Callable = lambda t: t,
    **kwargs,
):
    dipoles = solve_for_dipoles(boundary, bc_transform)
    return evaluate_dipoles(boundary, dipoles, pointset, **kwargs)


def find_nearest(grid: Grid | Domain, source: Coordinates, target: Coordinates) -> np.ndarray:
    if isinstance(grid, Domain):
        grid = grid.interior
    z = grid.x + 1j * grid.y
    xieta = np.stack(
        [
            source.xi[grid.mask],
            source.eta[grid.mask],
        ],
        axis=1,
    )
    z_guess = griddata(xieta, z, (target.xi.flatten(), target.eta.flatten()), method="nearest")
    return np.stack([z_guess.real, z_guess.imag], axis=1)


def find_newton(
    boundary: GSB | BoundaryCollection,
    dipoles: Dipoles,
    target: Coordinates,
    xy_guess,
    tolerance=1e-8,
    max_iteration=100,
    log=True,
) -> np.ndarray:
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
        xi, xi_dx, xi_dy = evaluate_dipole(boundary, pointset, dipoles.xi, gradient=True)
        eta, eta_dx, eta_dy = evaluate_dipole(boundary, pointset, dipoles.eta, gradient=True)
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
