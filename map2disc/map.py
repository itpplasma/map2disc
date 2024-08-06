"""High-level module for the map2disc package.

Provides a BoundaryConformingMapping class as high-level interface."""

from typing import Callable, Literal
import logging
from functools import partial

import numpy as np

from . import core, zernike, types, utils


class BoundaryConformingMapping:
    """A boundary conforming (polar-like) mapping from the unit disk to a domain in the plane.

    Attributes
    ----------
    curve
        Callable representing the boundary of the target domain. [0, 2π] → R², t → (x,y)
    base
        ZernikeBase object, discretizing the mapping.
    boundary
        GlobalSmoothBoundary object, discretizing the boundary of the domain.
    domain
        Domain object with the underlying grid, discretizing the domain.
    dipoles
        Dipole charges on the boundary points.
    coords
        Coordinates object, discretizing the mapping from the domain to the unit disk for the grid defined by `domain`.
    cx, cy
        Coefficients of the Zernike expansion of the mapping from the unit disk to the domain.
    Vdm_cond
        Condition number of the Vandermonde matrix for the Zernike base.
    """

    def __init__(
        self,
        curve: Callable,
        M: int,
        Nt: int = 100,
        Ng: tuple[int, int] = (200, 200),
        transform: Callable | Literal["arclength"] | None = None,
        ZernikeBase: type | Callable | Literal["fast", "scipy", "sympy"] = "fast",
    ):
        """Initialize a BoundaryConformingMapping."""
        # handle parameters
        if ZernikeBase == "fast":
            ZernikeBase = zernike.FastZernikeBase
        elif ZernikeBase in ("scipy", "sympy"):
            ZernikeBase = partial(zernike.ContainerZernikeBase, PolynomialClass=ZernikeBase)

        # set attributes
        self.curve: Callable = curve
        self._ZernikeBase = ZernikeBase
        self.base: zernike.ZernikeBase = ZernikeBase(M, M, "ansi")  # triangular basis

        self.boundary: core.GSB = core.get_boundary(curve, Nt)
        if transform is None:
            self.transform: Callable = lambda t: t  # identity transform
        elif transform == "arclength":
            self.transform: Callable = utils.arclength_transform(self.boundary)
        else:
            self.transform: Callable = transform
        self.domain: types.Domain = core.get_domain(self.boundary, *Ng)

        # init empty attributes (to be filled by solve)
        self.dipoles: types.Dipoles | None = None
        self.coords: types.Coordinates | None = None
        self.cx: np.ndarray | None = None
        self.cy: np.ndarray | None = None
        self.Vdm_cond: float | None = None

        # check orientation of the boundary
        # pybie2d assumes that the boundary is oriented (winds) counter-clockwise (w = +1)
        i = np.random.randint(0, self.domain.interior.x.size)
        inside_point = self.domain.interior.x[i], self.domain.interior.y[i]
        w = core.winding_number(self.boundary.x, self.boundary.y, *inside_point)
        if w == -1:
            self.curve = lambda t: curve(2 * np.pi - t)
            self.boundary = core.get_boundary(self.curve, Nt)
            w = core.winding_number(self.boundary.x, self.boundary.y, *inside_point)
            if w != 1:
                raise RuntimeError("Reversing the boundary did not fix the orientation.")
        elif w != 1:
            raise RuntimeError(
                f"The boundary is not oriented correctly. Has winding number {w} around {inside_point}."
            )

    def solve_domain2disk(self):
        """Forward solve for the mapping from the domain to the unit disk."""
        # forward solve
        self.dipoles = core.solve_for_dipoles(self.boundary, self.transform)
        self.coords = core.evaluate_dipoles(self.boundary, self.dipoles, self.domain.interior)

    def solve_disk2domain(
        self,
        method: Literal["interpolate", "project"] = "interpolate",
        log: bool = False,
    ):
        """Solve for the mapping from the unit disk to the domain.

        Parameters
        ----------
        method
            Method for solving the mapping coefficients. Either 'interpolate' or 'project'.
        log
            Whether to log additional information.
        """
        if method == "interpolate":
            self.cx, self.cy = self.interpolate(log=log)
        elif method == "project":
            self.cx, self.cy = self.project(log=log)
        else:
            raise ValueError("Unknown method. Choose 'interpolate' or 'project'")

    def interpolate(self, log=False):
        """Interpolate the mapping onto the Zernike basis.

        Parameters
        ----------
        log
            Whether to log additional information.
        """
        # find the interior interpolation points in the mapping
        interior_ips = types.Coordinates(*self.base.interpolation_points_interior)
        guess = core.inverse_interpolate(self.domain, self.coords, interior_ips)
        x_ip, y_ip = core.inverse_newton(
            self.boundary, *self.dipoles, interior_ips, guess, log=log
        ).T
        # boundary condition for interpolation points at the boundary
        x_ipb, y_ipb = self.curve(self.base.interpolation_points_boundary_t)

        # Vandermonde matrix - basis functions evaluated at the interpolation points
        Vdm = self.base.eval_xy(*self.base.interpolation_points)
        self.Vdm_cond = np.linalg.cond(Vdm)
        if log:
            logging.info(f"Condition number of the Vandermonde matrix: {self.Vdm_cond}")

        cx = np.linalg.solve(Vdm, np.concatenate([x_ipb, x_ip]))
        cy = np.linalg.solve(Vdm, np.concatenate([y_ipb, y_ip]))
        return cx, cy

    def project(self, log=False):
        """Project the mapping onto the Zernike basis.

        Parameters
        ----------
        log
            Whether to log additional information.
        """
        rho, theta, dA = self.base.integration_points
        rho_grid, theta_grid = np.meshgrid(rho, theta, indexing="ij")
        xi_grid, eta_grid = rho_grid * np.cos(theta_grid), rho_grid * np.sin(theta_grid)

        # find the integration points in the mapping
        integration_points = types.Coordinates(xi_grid, eta_grid)
        guess = core.inverse_interpolate(self.domain, self.coords, integration_points)
        x_intp, y_intp = core.inverse_newton(
            self.boundary, *self.dipoles, integration_points, guess, log=log
        ).T

        # basis functions evaluated at integration points
        phi = self.base.eval_rt_1d(rho, theta)  # shape (n_rho, n_theta, n_polynomials)

        cx = (
            np.sum(
                x_intp.reshape((rho.size, theta.size))[:, :, None] * phi * dA[:, None, None],
                axis=(0, 1),
            )
            / self.base.norm2
        )
        cy = (
            np.sum(
                y_intp.reshape((rho.size, theta.size))[:, :, None] * phi * dA[:, None, None],
                axis=(0, 1),
            )
            / self.base.norm2
        )
        return cx, cy

    def solve(
        self,
        method: Literal["interpolate", "project"] = "interpolate",
        log: bool = False,
    ):
        """Solve for the mapping coefficients."""
        self.solve_domain2disk()
        self.solve_disk2domain(method=method, log=log)

    def eval_g_xy(self, x: np.ndarray, y: np.ndarray) -> types.Coordinates:
        r"""Map a set of points, described by two arrays for the cartesian coordinates $x,y$
        on the target domain $\Omega$, to the respective points on the unit disk $D$ with the
        continuous map $g:\Omega \to D$."""
        if x.shape != y.shape:
            raise ValueError(
                f"Coordinate arrays x and y have differing shapes {x.shape} {y.shape}"
            )
        z = core.PointSet(x, y)
        return core.evaluate_dipoles(self.boundary, self.dipoles, z)

    def eval_ginv_xy(
        self, xi: np.ndarray, eta: np.ndarray, log=False
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Map a set of points, described by two arrays for the cartesian coordinates $\xi,\eta$
        on the unit disk $\xi^2+\eta^2 \leq 1$, to the respective points in the domain using the
        inverse of the continuous map $g^{-1}:D \to \Omega$ with Newton iterations."""
        if xi.shape != eta.shape:
            raise ValueError(
                f"Coordinate arrays xi and eta have differing shapes {xi.shape} {eta.shape}"
            )
        zeta = types.Coordinates(xi, eta)
        guess = core.inverse_interpolate(self.domain, self.coords, zeta)
        x, y = core.inverse_newton(self.boundary, *self.dipoles, zeta, guess, log=log).T
        return x, y

    def eval_xy(self, xi: np.ndarray, eta: np.ndarray):
        r"""Map a set of points, described by two arrays for the cartesian coordinates $\xi,\eta$
        on the unit disk $\xi^2+\eta^2 \leq 1$, to the respective points in the domain."""
        V = self.base.eval_xy(xi, eta)
        return np.stack([V @ self.cx, V @ self.cy], axis=0)

    eval = eval_xy

    def eval_rt(self, rho: np.ndarray, theta: np.ndarray):
        r"""Map a set of points, described by two arrays for the polar coordinates $\rho \in [0,1],
        \theta \in [0,2\pi]$ on the unit disk, to the respective points in the domain."""
        V = self.base.eval_rt(rho, theta)
        return np.stack([V @ self.cx, V @ self.cy], axis=0)

    def eval_rt_1d(self, rho: np.ndarray, theta: np.ndarray):
        r"""Map a set of points, described by the tensorproduct of two 1d arrays for the polar
        coordinates $\rho \in [0,1], \theta \in [0,2\pi]$ on the unit disk, to the respective
        points in the domain."""
        V = self.base.eval_rt_1d(rho, theta)
        return np.stack([V @ self.cx, V @ self.cy], axis=0)

    def eval_Jac_xy(self, xi: np.ndarray, eta: np.ndarray):
        r"""Compute the Jacobian determinant of the mapping, given two arrays for the cartesian
        coordinates $\xi,\eta$ on the unit disk."""
        Vdxi, Vdeta = self.base.eval_grad_xy(xi, eta)
        return (Vdxi @ self.cx) * (Vdeta @ self.cy) - (Vdxi @ self.cy) * (Vdeta @ self.cx)

    eval_Jac = eval_Jac_xy

    def eval_Jac_rt(self, rho: np.ndarray, theta: np.ndarray):
        r"""Compute the Jacobian determinant of the mapping, given two arrays for the polar
        coordinates $\rho \in [0,1], \theta \in [0,2\pi]$ on the unit disk."""
        Vdxi, Vdeta = self.base.eval_grad_rt(rho, theta)
        return (Vdxi @ self.cx) * (Vdeta @ self.cy) - (Vdxi @ self.cy) * (Vdeta @ self.cx)

    def eval_Jac_rt_1d(self, rho: np.ndarray, theta: np.ndarray):
        r"""Compute the Jacobian determinant of the mapping, given the tensorproduct of two 1d
        arrays for the polar coordinates $\rho \in [0,1], \theta \in [0,2\pi]$ on the unit disk."""
        Vdxi, Vdeta = self.base.eval_grad_rt_1d(rho, theta)
        return (Vdxi @ self.cx) * (Vdeta @ self.cy) - (Vdxi @ self.cy) * (Vdeta @ self.cx)

    def eval_grad_xy(self, xi: np.ndarray, eta: np.ndarray):
        r"""Compute the gradient (Jacobian matrix) of the mapping, given two arrays for the
        cartesian coordinates $\xi,\eta$ on the unit disk. Returns a 2x2 matrix for each point,
        with the first row containing $dx/d\xi$ and $dx/d\eta$ and the second row containing
        $dy/d\xi$ and $dy/d\eta$."""
        Vdxi, Vdeta = self.base.eval_grad_xy(xi, eta)
        return np.stack([[Vdxi @ self.cx, Vdeta @ self.cx], [Vdxi @ self.cy, Vdeta @ self.cy]])

    def eval_grad_rt(self, rho: np.ndarray, theta: np.ndarray):
        r"""Compute the gradient (Jacobian matrix) of the mapping, given two arrays for the polar
        coordinates $\rho \in [0,1], \theta \in [0,2\pi]$ on the unit disk. Returns a 2x2 matrix
        for each point, with the first row containing $dx/d\xi$ and $dx/d\eta$ and the second row
        containing $dy/d\xi$ and $dy/d\eta$."""
        Vdxi, Vdeta = self.base.eval_grad_rt(rho, theta)
        return np.stack([[Vdxi @ self.cx, Vdeta @ self.cx], [Vdxi @ self.cy, Vdeta @ self.cy]])

    def eval_grad_rt_1d(self, rho: np.ndarray, theta: np.ndarray):
        r"""Compute the gradient (Jacobian matrix) of the mapping, given the tensorproduct of two
        1d arrays for the polar coordinates $\rho \in [0,1], \theta \in [0,2\pi]$ on the unit disk.
        Returns a 2x2 matrix for each point, with the first row containing $dx/d\xi$ and $dx/d\eta$
        and the second row containing $dy/d\xi$ and $dy/d\eta$."""
        Vdxi, Vdeta = self.base.eval_grad_rt_1d(rho, theta)
        return np.stack([[Vdxi @ self.cx, Vdeta @ self.cx], [Vdxi @ self.cy, Vdeta @ self.cy]])

    @property
    def M(self):
        """Maximum number of modes in the Zernike base."""
        return self.base.M

    @M.setter
    def M(self, value):
        self.base = self._ZernikeBase(value, value, "ansi")
        self.cx = None
        self.cy = None
        self.Vdm_cond = None

    @property
    def Nt(self):
        """Number of boundary points."""
        return self.boundary.N

    @property
    def Ng(self):
        """Number of domain points in x and y direction."""
        return self.domain.grid.Nx, self.domain.grid.Ny
