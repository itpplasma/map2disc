"""High-level module for the map2disc package.

Provides a BoundaryConformingMapping class as high-level interface."""

from typing import Callable, Literal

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
        ZernikeBase: type | Callable = zernike.FastZernikeBase,
    ):
        """Initialize a BoundaryConformingMapping."""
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
                raise RuntimeError(
                    "Reversing the boundary did not fix the orientation."
                )
        elif w != 1:
            raise RuntimeError(
                f"The boundary is not oriented correctly. Has winding number {w} around {inside_point}."
            )

    def solve_domain2disk(self):
        """Forward solve for the mapping from the domain to the unit disk."""
        # forward solve
        self.dipoles = core.solve_for_dipoles(self.boundary, self.transform)
        self.coords = core.evaluate_dipoles(
            self.boundary, self.dipoles, self.domain.interior
        )

    def solve_disk2domain(self, log: bool = False):
        """Solve for the mapping from the unit disk to the domain.

        Parameters
        ----------
        log
            Whether to log additional information.
        """
        # inversion
        # interior interpolation points
        Vdm = self.base.eval_xy(*self.base.interpolation_points)  # Vandermonde matrix
        self.Vdm_cond = np.linalg.cond(Vdm)
        interior_ips = types.Coordinates(*self.base.interpolation_points_interior)
        guess = core.inverse_interpolate(self.domain, self.coords, interior_ips)
        x_ip, y_ip = core.inverse_newton(
            self.boundary, *self.dipoles, interior_ips, guess, log=log
        ).T
        # boundary condition for interpolation points at the boundary
        x_ipb, y_ipb = self.curve(self.base.interpolation_points_boundary_t)
        # solve for the coefficients
        self.cx = np.linalg.solve(Vdm, np.concatenate([x_ipb, x_ip]))
        self.cy = np.linalg.solve(Vdm, np.concatenate([y_ipb, y_ip]))

    def solve(self, log: bool = False):
        """Solve for the mapping coefficients."""
        self.solve_domain2disk()
        self.solve_disk2domain(log=log)

    def eval_xy(self, xi: np.ndarray, eta: np.ndarray):
        """Map a set of points on the unit disk in cartesian coordinates to the respective points in the domain."""
        V = self.base.eval_xy(xi, eta)
        return np.stack([V @ self.cx, V @ self.cy], axis=0)

    eval = eval_xy

    def eval_rt(self, rho: np.ndarray, theta: np.ndarray):
        """Map a set of points on the unit disk in polar coordinates to the respective points in the domain."""
        V = self.base.eval_rt(rho, theta)
        return np.stack([V @ self.cx, V @ self.cy], axis=0)

    def eval_Jac_xy(self, xi: np.ndarray, eta: np.ndarray):
        """Compute the Jacobian of the mapping."""
        Vdxi, Vdeta = self.base.eval_grad_xy(xi, eta)
        return (Vdxi @ self.cx) * (Vdeta @ self.cy) - (Vdxi @ self.cy) * (
            Vdeta @ self.cx
        )

    eval_Jac = eval_Jac_xy

    def eval_Jac_rt(self, rho: np.ndarray, theta: np.ndarray):
        """Compute the Jacobian of the mapping using polar coordinates."""
        Vdxi, Vdeta = self.base.eval_grad_rt(rho, theta)
        return (Vdxi @ self.cx) * (Vdeta @ self.cy) - (Vdxi @ self.cy) * (
            Vdeta @ self.cx
        )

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
