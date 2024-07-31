r"""Build Zernike polynomials

Build the Zernike polynomials using sympy, in closed form from the expressions in https://doi.org/10.1016/j.jcp.2010.11.011

The radial polynomial can be computed (with maximum degree $l\geq m$) via the Jacobi polynomial ($P^{(\alpha,\beta)}_n(x)$)

$R^m_l(\rho) = (-1)^{\lfloor \frac{(l-m)}{2}\rfloor} \rho^m P^{(m,0)}_{\lfloor \frac{(l-m)}{2}\rfloor}(1-2\rho^2)$

and then the Zernike-Fourier base is computed as

$Z^m_l(\rho,\theta)= R^{|m|}_l(\rho)\left \{ \begin{array}{ll} \cos(m \theta) & m \geq 0 \\ \sin(|m| \theta) & m < 0 \end{array}  \right.$
"""

from typing import Literal
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
import logging
from abc import ABC, ABCMeta, abstractmethod

import numpy as np
import sympy as sym


class ZernikeBase(ABC, Sequence):
    """An orthogonal polynomial basis for the unit disc.

    There are no state changes in this class, only methods that return values based on the input parameters and initial conditions.
    Internally we will always use $x,y$ as the Cartesian coordinates on the unit disc.
    """

    def __init__(self, L: int, M: int = None, indexing: Literal["ansi", "fringe"] = "ansi"):
        """Initialize the Zernike base.

        Parameters
        ----------
        L
            The maximum radial degree of the Zernike polynomials.
        M : optional
            The maximum azimuthal mode number of the Zernike polynomials.
            Default None: no restriction on M, i.e. M = L for 'ansi', M = L // 2 for 'fringe'
        indexing : optional
            The indexing scheme to use. Either 'ansi' or 'fringe'.
            Default 'ansi'
        """
        if indexing not in ["ansi", "fringe"]:
            raise ValueError("The indexing scheme must be either 'ansi' or 'fringe'.")
        if indexing == "ansi" and M is not None and not L >= M >= 0:
            raise ValueError("'ansi' ZernikeBase requires L >= M >= 0.")
        if indexing == "fringe" and M is not None and not L / 2 >= M >= 0:
            raise ValueError("'fringe' ZernikeBase requires L / 2 >= M >= 0.")

        self.L = L
        if M is not None:
            self.M = M
        elif indexing == "ansi":
            self.M = L
        else:
            self.M = L // 2
        self.indexing = indexing

        # --- Select the Zernike polynomials --- #
        self._keys = []
        for l in range(0, self.L + 1):
            for m in range(-l, l + 1, 2):
                if abs(m) > self.M:
                    continue
                if indexing == "fringe" and abs(m) + l > L:
                    continue
                self._keys.append((l, m))

        self.size = len(self._keys)

    @property
    @abstractmethod
    def norm2(self) -> np.ndarray:
        """Return the squared L2 norm of the Zernike polynomials."""
        raise NotImplementedError

    @property
    def interpolation_points_rt(self):
        """Get collocation points on the unit disc, structured in terms of radial and poloidal coordinates.

        See https://arxiv.org/pdf/1511.00449.pdf for an analysis of different collocation nodes, here we use a simple set, that does not optimize the lebesque constant...
        They say its not a good idea to include the boundary points at rho=1, but we want to do this here, as we want the boundary to be represented exactly.

        FOR NOW, interpolation points are only given for a triangular ZernikeBase, i.e. L = M, ansi!

        Radially, its Chebychev-Lobatto points defined on [-1, 1], evaluated on the half interval rho=[0, 1], of degree M. so its nr = M // 2 + 1 points
        Poloidally, its equidistant, with nt[i] = 2 * M + 1 - 4 * i points at the rho[i]-position, and then always 4 less on the inner points.
        Must lead to number of points K = (M + 1) * (M + 2) // 2

        M = 1, K =  3: nr = 1, nt =  3
        M = 2, K =  6: nr = 2, nt =  5, 1
        M = 3, K = 10: nr = 2, nt =  7, 3
        M = 4, K = 15: nr = 3, nt =  9, 5, 1
        M = 5, K = 21: nr = 3, nt = 11, 7, 3
        M = 6, K = 28: nr = 4, nt = 13, 9, 5, 1

        rhoIP = cos(( i / M) * pi), i = 0 ... M // 2
        """
        if self.indexing != "ansi" or self.L != self.M:
            raise NotImplementedError(
                "Interpolation points are only implemented for a triangular ZernikeBase, i.e. 'ansi' indexing with L = M."
            )

        K = (self.M + 1) * (self.M + 2) // 2

        # Chebychev-Lobatto points on [-1, 1], evaluated on the half interval rho=[0, 1] of degree M.
        nr = self.M // 2 + 1
        r = np.cos((np.arange(nr) * np.pi) / self.M)
        # possible correction:
        # rho1d[i] = 1.160 * rho1d[i] -0.765 * rho1d[i]**2 + 0.605 * rho1d[i]**3

        t = []
        for i in range(r.size):
            nt = 2 * self.M + 1 - 4 * i
            t.append(np.linspace(0, 2 * np.pi, nt, endpoint=False))

        assert sum([ti.size for ti in t]) == K
        return r, t

    @property
    def interpolation_points(self):
        r, t = self.interpolation_points_rt
        # flatten r & t
        r = [np.full_like(ti, ri) for ri, ti in zip(r, t)]
        r, t = np.concatenate(r), np.concatenate(t)
        x, y = r * np.cos(t), r * np.sin(t)
        return np.stack((x, y), axis=0)

    @property
    def interpolation_points_interior(self):
        r, t = self.interpolation_points_rt
        # flatten r & t
        r = [np.full_like(ti, ri) for ri, ti in zip(r, t)]
        r, t = np.concatenate(r[1:]), np.concatenate(t[1:])
        x, y = r * np.cos(t), r * np.sin(t)
        return np.stack((x, y), axis=0)

    @property
    def interpolation_points_boundary_t(self):
        r, t = self.interpolation_points_rt
        return t[0]

    @property
    def integration_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the integration points on the unit disk.

        Equidistant point in the poloidal direction and Gauss-Legendre points in the radial direction.
        Returns 1d arrays of rho, theta and the differential area element dA of the same shape as rho (constant along theta).
        """
        from scipy.special import roots_legendre

        n_theta = 4 * (2 * self.M + 1)
        dtheta = 2 * np.pi / n_theta
        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        # gauss points in the interval [-1, 1]
        n_rho = 4 * (self.M + 1)
        rho, drho = roots_legendre(n_rho)
        # rescale to [0, 1]
        rho = 0.5 * (rho + 1)
        drho /= 2
        # weights
        dA = rho * drho * dtheta
        assert np.isclose(np.sum(dA) * n_theta, np.pi)
        return rho, theta, dA

    def __getitem__(self, key: int | tuple[int, int]):
        """Return the Zernike polynomial with indices (l, m) or the k-th polynomial in the base."""
        if isinstance(key, tuple):  # assume (l, m)
            return key
        elif isinstance(key, int):  # assume k in 0 ... size - 1
            return self._keys[key]
        else:
            raise TypeError(
                f"{self.__class__.__name__} indices must be integers or tuples of integers, not {type(key)}."
            )

    def __contains__(self, key):
        if isinstance(key, tuple):
            return key in self._keys
        elif isinstance(key, int):
            return 0 <= key < self.size
        return False

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self._keys)

    def keys(self):
        return self._keys

    def values(self):
        return self._keys

    def __eq__(self, other):
        if isinstance(other, self.__class__):
            return self.L == other.L and self.M == other.M and self.indexing == other.indexing
        return False

    @abstractmethod
    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Evaluate the Zernike polynomials at the given cartesian coordinates."""
        raise NotImplementedError

    @abstractmethod
    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray) -> np.ndarray:
        """Evaluate the Zernike polynomials at the given polar coordinates."""
        raise NotImplementedError

    def eval_rt_1d(self, r: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Evaluate the Zernike polynomials at the given polar coordinates, given 1d arrays in r and t."""
        if r.ndim != 1 or t.ndim != 1:
            raise ValueError(f"r and t must be 1d arrays, not {r.ndim}d and {t.ndim}d.")
        r, t = np.meshgrid(r, t, indexing="ij")
        return self.eval_rt(r, t)

    @abstractmethod
    def eval_grad_xy(
        self, x: float | np.ndarray, y: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the gradient of all Zernike polynomials at the given cartesian coordinates."""
        raise NotImplementedError

    @abstractmethod
    def eval_grad_rt(
        self, r: float | np.ndarray, t: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the gradient of all Zernike polynomials at the given polar coordinates."""
        raise NotImplementedError

    def eval_grad_rt_1d(self, r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the gradient of all Zernike polynomials at the given polar coordinates, given 1d arrays in r and t."""
        if r.ndim != 1 or t.ndim != 1:
            raise ValueError(f"r and t must be 1d arrays, not {r.ndim}d and {t.ndim}d.")
        r, t = np.meshgrid(r, t, indexing="ij")
        return self.eval_grad_rt(r, t)


class FastZernikeBase(ZernikeBase):
    """A Zernike polynomial basis without polynomial objects, only optimized evaluation functions."""

    @property
    def norm2(self) -> np.ndarray:
        n = np.zeros(self.size)
        for k, (l, m) in enumerate(self.keys()):
            divisor = (l + 1) * (1 + 1 * (m != 0))
            n[k] = np.pi / divisor
        return n

    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike polynomials at the given cartesian coordinates."""
        r, t = np.sqrt(x * x + y * y), np.arctan2(y, x)
        return self.eval_rt(r, t)

    def _preeval_rhobase(self, r: np.ndarray):
        from scipy.special import eval_jacobi

        rhobase = {}

        rho = 1 - 2 * r * r
        for l, m in self.keys():
            mabs = abs(m)
            if (l, mabs) in rhobase:
                continue

            njac = (l - mabs) // 2
            if njac == 0:
                jac = 1.0
            else:
                nsgn = (-1) ** njac
                jac = nsgn * eval_jacobi(njac, mabs, 0, rho)

            if mabs == 0:
                rhobase[l, mabs] = jac
            elif mabs == 1:
                rhobase[l, mabs] = r * jac
            else:
                rhobase[l, mabs] = r**mabs * jac
        return rhobase

    def _preeval_cosm_sinm(self, t: np.ndarray):
        cosm = {}
        sinm = {}
        for l, m in self.keys():
            mabs = abs(m)
            if m > 0 and mabs not in cosm:
                cosm[mabs] = np.cos(mabs * t)
            elif m < 0 and mabs not in sinm:
                sinm[mabs] = np.sin(mabs * t)
        return cosm, sinm

    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """
        Evaluate all Zernike polynomials at the given polar coordinates,
        given any nd array in r and t. Routine makes the tensor-product in (r,t) for performance.
        """
        r, t = np.broadcast_arrays(r, t)
        out = np.empty((*r.shape, self.size), dtype=float)
        rhobase = self._preeval_rhobase(r)
        cosm, sinm = self._preeval_cosm_sinm(t)
        for k, (l, m) in enumerate(self.keys()):
            mabs = abs(m)
            if m == 0:
                out[..., k] = rhobase[l, mabs]
            elif m > 0:
                out[..., k] = rhobase[l, mabs] * cosm[mabs]
            else:  # m < 0
                out[..., k] = rhobase[l, mabs] * sinm[mabs]
        return out

    def eval_rt_1d(self, r: np.ndarray, t: np.ndarray):
        """
        Evaluate all Zernike polynomials at the given polar coordinates,
        given a 1d array in r and t, to make even more use of the tensor-product in (r,t) for performance.
        """
        if r.ndim != 1 or t.ndim != 1:
            raise ValueError(f"r and t must be 1d arrays, not {r.ndim}d and {t.ndim}d.")

        out = np.empty((r.size, t.size, self.size), dtype=float)
        rhobase = self._preeval_rhobase(r)
        cosm, sinm = self._preeval_cosm_sinm(t)
        for k, (l, m) in enumerate(self.keys()):
            mabs = abs(m)
            if m == 0:
                out[..., k] = np.outer(rhobase[l, mabs], np.ones(t.size))
            elif m > 0:
                out[..., k] = np.outer(rhobase[l, mabs], cosm[mabs])
            else:
                out[..., k] = np.outer(rhobase[l, mabs], sinm[mabs])
        return out

    def eval_grad_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the gradient of all Zernike polynomials at the given cartesian coordinates."""
        r, t = np.sqrt(x * x + y * y), np.arctan2(y, x)
        return self.eval_grad_rt(r, t)

    def _preeval_rhobase_grad(self, r: np.ndarray):
        from scipy.special import eval_jacobi

        rho = 1 - 2 * r**2
        rhobase_over_r = {}
        rhobase_dr = {}
        for k, (l, m) in enumerate(self.keys()):
            mabs = abs(m)
            if (l, mabs) in rhobase_dr:
                continue

            njac = (l - mabs) // 2
            if njac == 0:  # mabs=l=0
                jac = 1.0
                djac = 0.0
            else:
                nsgn = (-1) ** (njac)
                jac = nsgn * eval_jacobi(njac, mabs, 0, rho)
                # jac=P_n^(a,b)(rho) djac/drho = 1/2(n+a+b+1) P_(n-1)^(a+1,b+1)(rho)
                # djac/dr = drho/dr djac/drho = -4*r *djac/drho =-2*r(n+a+b+1)P_(n-1)^(b+1,a+1)(-rho)
                djac = -2 * r * nsgn * (njac + mabs + 1)
                djac *= eval_jacobi(njac - 1, mabs + 1, 1, rho)

            if mabs == 0:
                # rhobase_over_r[l,mabs]   =  jac/r  # not used!!
                rhobase_dr[l, mabs] = djac
            elif mabs == 1:
                rhobase_over_r[l, mabs] = jac
                rhobase_dr[l, mabs] = r * djac + jac
            else:
                rhobase_over_r[l, mabs] = r ** (mabs - 1) * jac
                rhobase_dr[l, mabs] = r ** (mabs - 1) * (r * djac + mabs * jac)
        return rhobase_over_r, rhobase_dr

    def eval_grad_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the gradient of all Zernike polynomials at the given polar coordinates,
        given any nd array in r and t. Routine makes the tensor-product in (r,t) for performance.
        """
        from scipy.special import eval_jacobi

        r, t = np.broadcast_arrays(r, t)
        dx = np.empty((*r.shape, self.size), dtype=float)
        dy = np.empty((*r.shape, self.size), dtype=float)
        rhobase_over_r, rhobase_dr = self._preeval_rhobase_grad(r)
        cosm, sinm = self._preeval_cosm_sinm(t)
        cost = np.cos(t)
        sint = np.sin(t)
        for k, (l, m) in enumerate(self.keys()):
            mabs = abs(m)
            # df/dx=cos(t)*df/dr - sin(t) * 1/r*df/dt
            # df/dy=sin(t)*df/dr + cos(t) * 1/r*df/dt
            if m == 0:
                dx[..., k] = cost * rhobase_dr[l, mabs]
                dy[..., k] = sint * rhobase_dr[l, mabs]
            elif m > 0:
                dfdr = rhobase_dr[l, mabs] * cosm[mabs]
                dfdt = rhobase_over_r[l, mabs] * sinm[mabs] * (-mabs)
                dx[..., k] = cost * dfdr - sint * dfdt
                dy[..., k] = sint * dfdr + cost * dfdt
            else:  # m < 0
                dfdr = rhobase_dr[l, mabs] * sinm[mabs]
                dfdt = rhobase_over_r[l, mabs] * cosm[mabs] * (mabs)
                dx[..., k] = cost * dfdr - sint * dfdt
                dy[..., k] = sint * dfdr + cost * dfdt
        return dx, dy

    def eval_grad_rt_1d(self, r: np.ndarray, t: np.ndarray):
        """
        Evaluate gradient of the Zernike polynomials at the given polar coordinates,
        given a 1d array in r and t, to make even more use of the tensor-product in (r,t) for performance.
        """
        from scipy.special import eval_jacobi

        if r.ndim != 1 or t.ndim != 1:
            raise ValueError(f"r and t must be 1d arrays, not {r.ndim}d and {t.ndim}d.")

        dx = np.empty((r.size, t.size, self.size), dtype=float)
        dy = np.empty((r.size, t.size, self.size), dtype=float)
        rhobase_over_r, rhobase_dr = self._preeval_rhobase_grad(r)
        cosm, sinm = self._preeval_cosm_sinm(t)
        cost = np.cos(t)
        sint = np.sin(t)
        for k, (l, m) in enumerate(self.keys()):
            mabs = abs(m)
            if m == 0:
                dx[..., k] = np.outer(rhobase_dr[l, mabs], cost)
                dy[..., k] = np.outer(rhobase_dr[l, mabs], sint)
            # fmt: off
            elif m > 0:
                # dfdr = np.outer(_rhobase_dr[l,mabs],_cosm[mabs])
                # dfdt = np.outer(_rhobase_over_r[l,mabs],_sinm[mabs]*(-mabs))
                dx[..., k] = (np.outer(rhobase_dr[l, mabs], cost * cosm[mabs])
                              - np.outer(rhobase_over_r[l, mabs], sint * sinm[mabs] * (-mabs)))
                dy[..., k] = (np.outer(rhobase_dr[l, mabs], sint * cosm[mabs])
                              + np.outer(rhobase_over_r[l, mabs], cost * sinm[mabs] * (-mabs)))
            else:  # m < 0
                dx[..., k] = (np.outer(rhobase_dr[l, mabs], cost * sinm[mabs])
                              - np.outer(rhobase_over_r[l, mabs], sint * cosm[mabs] * (mabs)))
                dy[..., k] = (np.outer(rhobase_dr[l, mabs], sint * sinm[mabs])
                              + np.outer(rhobase_over_r[l, mabs], cost * cosm[mabs] * (mabs)))
            # fmt: on
        return dx, dy


class ContainerZernikeBase(ZernikeBase, Mapping):
    """An orthogonal polynomial basis for the unit disc.

    There are no state changes in this class, only methods that return values based on the input parameters and initial conditions.
    Internally we will always use $x,y$ as the Cartesian coordinates on the unit disc.

    This implementation uses ZernikePolynomial objects.
    """

    def __init__(
        self,
        L: int,
        M: int = None,
        indexing: Literal["ansi", "fringe"] = "ansi",
        PolynomialClass: Literal["scipy", "sympy"] | type = "scipy",
    ):
        """Initialize the Zernike base.

        Parameters
        ----------
        L
            The maximum radial degree of the Zernike polynomials.
        M : optional
            The maximum azimuthal mode number of the Zernike polynomials.
            Default None: no restriction on M, i.e. M = L for 'ansi', M = L // 2 for 'fringe'
        indexing : optional
            The indexing scheme to use. Either 'ansi' or 'fringe'.
            Default 'ansi'
        PolynomialClass : optional
            The class to use for the Zernike polynomials. 'scipy' uses 'FastZernikePolynomial', 'sympy' uses 'SymbolicZernikePolynomial'.
            Default 'scipy'
        """
        super().__init__(L, M, indexing)
        if PolynomialClass == "scipy":
            PolynomialClass = FastZernikePolynomial
        elif PolynomialClass == "sympy":
            PolynomialClass = SymbolicZernikePolynomial

        # === Construct the Zernike polynomials === #
        self._base = OrderedDict()
        if isinstance(PolynomialClass, CachedType) and PolynomialClass.cache_enabled:
            PolynomialClass.load_cache()
        for l, m in self._keys:
            self._base[l, m] = PolynomialClass(l, m)
        if isinstance(PolynomialClass, CachedType) and PolynomialClass.cache_enabled:
            PolynomialClass.save_cache()

    @property
    def norm2(self) -> np.ndarray:
        return np.array([poly.norm2 for poly in self.values()])

    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike polynomials at the given cartesian coordinates."""
        x, y = np.broadcast_arrays(x, y)
        if getattr(self[0], "eval_vars", None) == "rt":
            return self.eval_rt(np.sqrt(x * x + y * y), np.arctan2(y, x))
        out = np.empty((*x.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            out[..., k] = poly.eval_xy(x, y)
        return out

    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the Zernike polynomials at the given polar coordinates."""
        r, t = np.broadcast_arrays(r, t)
        if getattr(self[0], "eval_vars", None) == "xy":
            return self.eval_xy(r * np.cos(t), r * np.sin(t))
        out = np.empty((*r.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            out[..., k] = poly.eval_rt(r, t)
        return out

    def eval_grad_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the gradient of all Zernike polynomials at the given cartesian coordinates."""
        x, y = np.broadcast_arrays(x, y)
        if getattr(self[0], "eval_vars", None) == "rt":
            return self.eval_grad_rt(np.sqrt(x * x + y * y), np.arctan2(y, x))
        dx = np.empty((*x.shape, self.size), dtype=float)
        dy = np.empty((*x.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            dx[..., k], dy[..., k] = poly.eval_grad_xy(x, y)
        return dx, dy

    def eval_grad_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the gradient of all Zernike polynomials at the given polar coordinates."""
        r, t = np.broadcast_arrays(r, t)
        if getattr(self[0], "eval_vars", None) == "xy":
            return self.eval_grad_xy(r * np.cos(t), r * np.sin(t))
        dx = np.empty((*r.shape, self.size), dtype=float)
        dy = np.empty((*r.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            dx[..., k], dy[..., k] = poly.eval_grad_rt(r, t)
        return dx, dy

    def __getitem__(self, key: int | tuple[int, int]):
        """Return the Zernike polynomial with indices (l, m) or the k-th polynomial in the base."""
        if isinstance(key, tuple):  # assume (l, m)
            return self._base[key]
        elif isinstance(key, int):  # assume k in 0 ... size - 1
            return self._base[self._keys[key]]
        else:
            raise TypeError(
                f"{self.__class__.__name__} indices must be integers or tuples of integers, not {type(key)}."
            )

    def __contains__(self, key):
        if isinstance(key, tuple):
            return key in self._base
        elif isinstance(key, int):
            return 0 <= key < self.size
        elif key in self._base.values():
            return True
        return False

    def values(self):
        return self._base.values()

    def items(self):
        return self._base.items()


# === Zernike Polynomials === #


class CachedType(ABCMeta):
    """Metaclass for caching Zernike polynomials.

    Note: As a metaclass, we use `cls` instead of `self` as the objects of the metaclass are classes.
    """

    def __init__(cls, name, bases, dct):
        super().__init__(name, bases, dct)
        cls._cache: dict[tuple[int, int]] = {}
        cls._cache_path = Path.home() / ".cache" / "map2disc_zernike_cache.json"
        cls._cache_enabled = True

    # override class instantiation
    def __call__(cls, l: int, m: int):
        if not cls.cache_enabled:
            return super().__call__(l, m)

        if (l, m) not in cls._cache:
            cls._cache[l, m] = super().__call__(l, m)
        return cls._cache[l, m]

    @property
    def cache_enabled(cls):
        return cls._cache_enabled

    @cache_enabled.setter
    def cache_enabled(cls, value: bool):
        cls._cache_enabled = value

    @property
    def cache_path(cls):
        return cls._cache_path

    @cache_path.setter
    def cache_path(cls, value: Path | str):
        cls._cache_path = Path(value)

    def clear_cache(cls):
        keys = list(cls._cache.keys())
        for key in keys:
            del cls._cache[key]

    def save_cache(cls):
        """Save the cache to a file.

        Pickle cannot serialize sympy.lambdify functions.
        Dill would be an option but it is not installed by default.
        """
        import time

        t0 = time.time()
        try:
            import json

            data = [obj.to_dict() for obj in cls._cache.values()]
            with open(cls._cache_path, "w") as f:
                json.dump(data, f)
        except Exception as e:
            logging.warning(f"Failed to save {cls} cache: {e}")
        logging.error(f"Saved {cls} cache in {time.time() - t0:.2f} seconds.")

    def load_cache(cls):
        import time

        t0 = time.time()
        try:
            import json

            with open(cls._cache_path, "r") as f:
                data = json.load(f)
            for d in data:
                obj = cls.from_dict(d)
                if obj.key not in cls._cache:
                    cls._cache[obj.key] = obj
        except FileNotFoundError:
            pass
        except Exception as e:
            logging.warning(f"Failed to load {cls} cache: {e}")
        logging.error(f"Loaded {cls} cache in {time.time() - t0:.2f} seconds.")


class ZernikePolynomial(ABC):
    """A Zernike polynomial in the unit disc."""

    def __init__(self, l: int, m: int):
        """Initialize the Zernike polynomial.

        Parameters
        ----------
        l
            The radial degree of the Zernike polynomial.
        m
            The azimuthal mode number of the Zernike polynomial.
        """
        if not l >= abs(m) or m % 2 != l % 2:
            raise ValueError(
                "Zernike polynomials only exist for l >= |m| and l, m of the same parity."
            )

        self.l = l
        self.m = m

        # --- square of the L2 norm --- #
        divisor = (l + 1) * (1 + 1 * (m != 0))
        self.symbolic_norm2 = sym.pi / divisor
        self.norm2 = np.pi / divisor

    def __eq__(self, other):
        """Equality operator for Zernike Polynomials."""
        if isinstance(other, self.__class__):
            return self.l == other.l and self.m == other.m
        return False

    @property
    @abstractmethod
    def eval_vars(self) -> Literal["xy", "rt"]:
        """Return the preferred evaluation variables. Set as class attribute."""
        raise NotImplementedError

    @abstractmethod
    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial with cartesian coordinates."""
        raise NotImplementedError

    @abstractmethod
    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the Zernike Polynomial with polar coordinates."""
        raise NotImplementedError

    def eval_grad_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the gradient of the Zernike Polynomial with cartesian coordinates."""
        raise NotImplementedError

    def eval_grad_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the gradient of the Zernike Polynomial with polar coordinates."""
        raise NotImplementedError


class FastZernikePolynomial(ZernikePolynomial):
    eval_vars = "rt"

    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial."""
        r, t = np.sqrt(x * x + y * y), np.arctan2(y, x)
        return self.eval_rt(r, t)

    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the Zernike Polynomial."""
        r, t = np.broadcast_arrays(r, t)
        out = self._eval_r(r) * self._eval_t(t)
        out = np.broadcast_to(out, r.shape)
        if issubclass(out.dtype.type, np.integer):
            out = out.astype(float)
        if out.size == 1:
            return out.item()
        return out

    def _eval_r(self, r: float | np.ndarray):
        """Directly evaluate the radial part of the Zernike Polynomial."""
        from scipy.special import eval_jacobi

        l, mabs = self.l, abs(self.m)
        return (
            (-1) ** ((l - mabs) // 2)
            * r**mabs
            * eval_jacobi((l - mabs) // 2, mabs, 0, (1.0 - 2.0 * r**2))
        )

    def _eval_t(self, t: float | np.ndarray):
        """Directly evaluate the azimuthal part of the Zernike Polynomial."""
        if self.m == 0:
            return 1.0
        elif self.m > 0:
            return np.cos(self.m * t)
        else:  # m<0
            return np.sin(-self.m * t)


class SymbolicZernikePolynomial(ZernikePolynomial, metaclass=CachedType):
    eval_vars = "xy"
    symbols = sym.symbols("x y r t", real=True)
    x, y, r, t = symbols

    def __init__(self, l: int, m: int):
        """Initialize the Zernike polynomial.

        Parameters
        ----------
        l
            The radial degree of the Zernike polynomial.
        m
            The azimuthal mode number of the Zernike polynomial.
        """
        super().__init__(l, m)
        # --- Construct the Zernike polynomial --- #
        symbolic_rt = self._polynomial_rt(l, m)
        # horner sorting for fast / accurate lambdify to numpy
        self.symbolic = sym.horner(self._polynomial_rt_to_xy(symbolic_rt))
        self.dx_symbolic = sym.horner(sym.diff(self.symbolic, self.x))
        self.dy_symbolic = sym.horner(sym.diff(self.symbolic, self.y))

        self._eval = sym.lambdify((self.x, self.y), self.symbolic, "numpy")
        self._eval_dx = sym.lambdify((self.x, self.y), self.dx_symbolic, "numpy")
        self._eval_dy = sym.lambdify((self.x, self.y), self.dy_symbolic, "numpy")

    @property
    def key(self) -> tuple[int, int]:
        return self.l, self.m

    def to_dict(self) -> dict:
        return dict(
            l=self.l,
            m=self.m,
            symbolic=str(self.symbolic),
            dx_symbolic=str(self.dx_symbolic),
            dy_symbolic=str(self.dy_symbolic),
        )

    @classmethod
    def from_dict(cls, data: dict) -> "ZernikePolynomial":
        self = cls.__new__(cls)
        self.l = data["l"]
        self.m = data["m"]
        self.symbolic = sym.sympify(data["symbolic"], locals={"x": cls.x, "y": cls.y})
        self.dx_symbolic = sym.sympify(data["dx_symbolic"], locals={"x": cls.x, "y": cls.y})
        self.dy_symbolic = sym.sympify(data["dy_symbolic"], locals={"x": cls.x, "y": cls.y})

        # --- continue with initialization --- #
        self._eval = sym.lambdify((self.x, self.y), self.symbolic, "numpy")
        self._eval_dx = sym.lambdify((self.x, self.y), self.dx_symbolic, "numpy")
        self._eval_dy = sym.lambdify((self.x, self.y), self.dy_symbolic, "numpy")

        divisor = (self.l + 1) * (1 + 1 * (self.m != 0))
        self.symbolic_norm2 = sym.pi / divisor
        self.norm2 = np.pi / divisor
        return self

    # --- Evaluation --- #

    def eval_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial."""
        x, y = np.broadcast_arrays(x, y)
        out = self._eval(x, y)
        out = np.broadcast_to(out, x.shape)
        if issubclass(out.dtype.type, np.integer):
            out = out.astype(float)
        if out.size == 1:
            return out.item()
        return out

    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the Zernike Polynomial with polar coordinates."""
        x, y = r * np.cos(t), r * np.sin(t)
        return self.eval_xy(x, y)

    def eval_xy_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial symbolically."""
        x, y = np.broadcast_arrays(x, y)
        out = np.empty(x.size, dtype=float)

        for i, (xi, yi) in enumerate(zip(x.flatten(), y.flatten())):
            out[i] = (self.symbolic.subs({self.x: xi, self.y: yi})).evalf()

        out = out.reshape(x.shape)
        if out.size == 1:
            return out.item()
        return out

    def eval_grad_xy(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the gradient of the Zernike Polynomial."""
        x, y = np.broadcast_arrays(x, y)
        dx = np.broadcast_to(self._eval_dx(x, y), x.shape)
        if issubclass(dx.dtype.type, np.integer):
            dx = dx.astype(float)
        dy = np.broadcast_to(self._eval_dy(x, y), y.shape)
        if issubclass(dy.dtype.type, np.integer):
            dy = dy.astype(float)
        if x.size == 1:
            return dx.item(), dy.item()
        return dx, dy

    def eval_grad_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the gradient of the Zernike Polynomial with polar coordinates."""
        x, y = r * np.cos(t), r * np.sin(t)
        return self.eval_grad_xy(x, y)

    def eval_grad_xy_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial symbolically."""
        x, y = np.broadcast_arrays(x, y)
        dx = np.empty(x.size, dtype=float)
        dy = np.empty(y.size, dtype=float)
        dx_sym = self.symbolic.diff(self.x)
        dy_sym = self.symbolic.diff(self.y)
        for i, (xi, yi) in enumerate(zip(x.flatten(), y.flatten())):
            dx[i] = (dx_sym.subs({self.x: xi, self.y: yi})).evalf()
            dy[i] = (dy_sym.subs({self.x: xi, self.y: yi})).evalf()
        dx = dx.reshape(x.shape)
        dy = dy.reshape(y.shape)
        if dx.size == 1:
            return dx.item(), dy.item()
        return dx, dy

    # --- Construction helpers --- #

    @classmethod
    def _radial_polynomial(cls, l: int, m: int):
        """Radial part of zernike base, of maximal polynomial degree $l$, with $l >= m$.

        $R^m_l(r) = (-1)^{(l-m)/2} r^m JP^{m,0}_{(l-m)/2}(1-2*r^2)$
        from doi: https://doi.org/10.1016/j.jcp.2010.11.011
        """
        if not l >= m >= 0:
            raise ValueError("The radial polynomial requires l > m >= 0.")
        return (
            (-1) ** ((l - m) // 2) * cls.r**m * sym.jacobi((l - m) // 2, m, 0, (1 - 2 * cls.r**2))
        )

    @classmethod
    def _cosm(cls, m: int):
        r"""Recursive expansion of $\cos(m t)$ in terms of $\cos(t)$ and $\sin(t)$."""
        if m < 0:
            raise ValueError("m must be positive or zero.")
        if m == 0:
            return 1
        elif m == 1:
            return sym.cos(cls.t)
        else:
            return sym.cos(cls.t) * cls._cosm(m - 1) - sym.sin(cls.t) * cls._sinm(m - 1)

    @classmethod
    def _sinm(cls, m: int):
        r"""Recursive expansion of $\sin(m t)$ in terms of $\cos(t)$ and $\sin(t)$."""
        if m < 0:
            raise ValueError("m must be positive or 0.")
        if m == 0:
            return 0
        elif m == 1:
            return sym.sin(cls.t)
        else:
            return sym.sin(cls.t) * cls._cosm(m - 1) + sym.cos(cls.t) * cls._sinm(m - 1)

    @classmethod
    def _polynomial_rt(cls, l: int, m: int):
        """tensor-product of radial polynomial in r and cos(m * t) if m >= 0 and sin(|m| * t) if m < 0
        from doi: https://doi.org/10.1016/j.jcp.2010.11.011
        """
        if l < abs(m):
            raise ValueError("l must be greater than or equal to |m|")
        if m == 0:
            return cls._radial_polynomial(l, m)
        if m >= 0:
            return cls._radial_polynomial(l, m) * cls._cosm(m)
        else:
            return cls._radial_polynomial(l, -m) * cls._sinm(-m)

    @classmethod
    def _polynomial_rt_to_xy(cls, polynomial: sym.Expr):
        """Convert the polar Zernike polynomial to Cartesian coordinates.

        Note that for this to work, the polynomial should be decomposed into terms of r^2, r*cos(t) and r*sin(t).
        """
        polynomial_xy = (
            polynomial.expand()
            .subs(cls.r * sym.cos(cls.t), cls.x)
            .subs(cls.r * sym.sin(cls.t), cls.y)
            .subs(cls.r**2, cls.x**2 + cls.y**2)  # this has to be replaced last
        )
        assert polynomial_xy.free_symbols.issubset(
            {cls.x, cls.y}
        ), "Failed to convert the polar Zernike polynomial to Cartesian coordinates."
        return polynomial_xy


def disc_integral(phi_a: sym.Expr, phi_b: sym.Expr, coords: Literal["xy", "rt"] = "xy"):
    """Symbolicly integrate two functions of (x,y)/(r,t) against each other, over the unit disc (r=[0,1],t=[0,2pi])."""
    x, y, r, t = SymbolicZernikePolynomial.symbols
    if coords == "xy":
        phi_a = phi_a.subs(x, r * sym.cos(t)).subs(y, r * sym.sin(t))
        phi_b = phi_b.subs(x, r * sym.cos(t)).subs(y, r * sym.sin(t))
    return sym.integrate((sym.integrate(phi_a * phi_b * r, (r, 0, 1))), (t, 0, 2 * sym.pi))
