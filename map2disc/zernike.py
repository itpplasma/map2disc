"""Build Zernike polynomials

Build the Zernike polynomials using sympy, in closed form from the expressions in https://doi.org/10.1016/j.jcp.2010.11.011

The radial polynomial can be computed (with maximum degree $l\geq m$) via the Jacobi polynomial ($P^{(\alpha,\beta)}_n(x)$)

$R^m_l(\rho) = (-1)^{\lfloor \frac{(l-m)}{2}\rfloor} \rho^m P^{(m,0)}_{\lfloor \frac{(l-m)}{2}\rfloor}(1-2\rho^2)$

and then the Zernike-Fourier base is computed as

$Z^m_l(\rho,\theta)= R^{|m|}_l(\rho)\left \{ \begin{array}{ll} \cos(m \theta) & m \geq 0 \\ \sin(|m| \theta) & m < 0 \end{array}  \right.$
"""

from typing import Literal
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import numpy as np
import sympy as sym


class ZernikeBase(Mapping, Sequence):
    # ToDo: add required methods for Mapping and Sequence
    """An orthogonal polynomial basis for the unit disc.

    There are no state changes in this class, only methods that return values based on the input parameters and initial conditions.
    Internally we will always use $x,y$ as the Cartesian coordinates on the unit disc.
    """

    def __init__(
        self, L: int, M: int = None, indexing: Literal["ansi", "fringe"] = "ansi"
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
        """
        if indexing not in ["ansi", "fringe"]:
            raise ValueError("The indexing scheme must be either 'ansi' or 'fringe'.")
        if indexing == "ansi" and not L >= M >= 0:
            raise ValueError("'ansi' ZernikeBase requires L >= M >= 0.")
        if indexing == "fringe" and not L / 2 >= M >= 0:
            raise ValueError("'fringe' ZernikeBase requires L / 2 >= M >= 0.")

        self.L = L
        if M is not None:
            self.M = M
        elif indexing == "ansi":
            self.M = L
        else:
            self.M = L // 2
        self.indexing = indexing

        # --- Construct the Zernike polynomials --- #
        self._base = OrderedDict()
        for l in range(0, self.L + 1):
            for m in range(-l, l + 1, 2):
                if abs(m) > self.M:
                    continue
                if indexing == "fringe" and abs(m) + l > L:
                    continue
                self._base[l, m] = ZernikePolynomial(l, m)

        self.size = len(self._base)

    def eval(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike polynomials at the given coordinates."""
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            # ToDo: better with try/except to support numpy-like arrays?
            if x.shape != y.shape:
                raise ValueError("x and y must have the same shape.")
            out = np.empty((self.size, x.size), dtype=float)
            for k, poly in enumerate(self.values()):
                out[k, :] = poly.eval(x.flatten(), y.flatten())
            return out
        return np.array([poly.eval(x, y) for poly in self.values()])

    def eval_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike polynomials symbolically at the given coordinates."""
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            if x.shape != y.shape:
                raise ValueError("x and y must have the same shape.")
            out = np.empty((self.size, x.size), dtype=float)
            for k, poly in enumerate(self.values()):
                out[k, :] = poly.eval_sym(x.flatten(), y.flatten())
            return out
        return np.array([poly.eval_sym(x, y) for poly in self.values()])

    def __getitem__(self, key: int | tuple[int, int]):
        """Return the Zernike polynomial with indices (l, m) or the k-th polynomial in the base."""
        if isinstance(key, tuple):  # assume (l, m)
            return self._base[key]
        elif isinstance(key, int):  # assume k in 0 ... size - 1
            return self._base[list(self._base.keys())[key]]
        else:
            raise TypeError(
                f"{self.__class__.__name__} indices must be integers or tuples of integers, not {type(key)}."
            )

    def __contains__(self, key):
        if isinstance(key, tuple):
            return key in self._base
        elif isinstance(key, int):
            return 0 <= key < self.size
        elif isinstance(key, ZernikePolynomial):
            return (key.l, key.m) in self._base
        return False

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self._base)

    def keys(self):
        return self._base.keys()

    def items(self):
        return self._base.items()

    def values(self):
        return self._base.values()

    def __eq__(self, other):
        if isinstance(other, self.__class__):
            return (
                self.L == other.L
                and self.M == other.M
                and self.indexing == other.indexing
            )
        return False


class ZernikePolynomial:
    """A Zernike polynomial in the unit disc."""

    x, y, r, t = symbols = sym.symbols("x y r t")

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

        # --- Construct the Zernike polynomial --- #
        self.symbolic_rt = self._polynomial_rt(l, m)
        self.symbolic = self._polynomial_rt_to_xy(self.symbolic_rt)
        self.eval = sym.lambdify((self.x, self.y), sym.horner(self.symbolic), "numpy")

        # --- square of the L2 norm --- #
        divisor = (l + 1) * (1 + 1 * (m != 0))
        self.symbolic_norm2 = sym.pi / divisor
        self.norm2 = np.pi / divisor

    def eval_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial symbolically."""
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            out = np.empty(x.size, dtype=float)
            for i, (x, y) in enumerate(zip(x.flatten(), y.flatten())):
                out[i] = self.symbolic.evalf(subs={self.x: x, self.y: y})
            return out
        return self.symbolic.evalf(subs={self.x: x, self.y: y})

    def __eq__(self, other):
        if isinstance(other, self.__class__):
            return self.l == other.l and self.m == other.m
        return False

    @classmethod
    def _radial_polynomial(cls, l: int, m: int):
        """Radial part of zernike base, of maximal polynomial degree $l$, with $l >= m$.

        $R^m_l(r) = (-1)^{(l-m)/2} r^m JP^{m,0}_{(l-m)/2}(1-2*r^2)$
        from doi: https://doi.org/10.1016/j.jcp.2010.11.011
        """
        if not l >= m >= 0:
            raise ValueError("The radial polynomial requires l > m >= 0.")
        return (
            (-1) ** ((l - m) // 2)
            * cls.r**m
            * sym.jacobi((l - m) // 2, m, 0, (1 - 2 * cls.r**2))
        )

    @classmethod
    def _cosm(cls, m: int):
        """Recursive expansion of $cos(m t)$ in terms of $cos(t)$ and $sin(t)$."""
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
        """
        return $sin(mt)=sin(t)cos((m-1)t)+cos(t)sin((m-1)t)$
        recursively called, such that only an expression of products of $cos(t),sin(t)$ remains.
        """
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
    x, y, r, t = ZernikePolynomial.symbols
    if coords == "xy":
        phi_a = phi_a.subs(x, r * sym.cos(t)).subs(y, r * sym.sin(t))
        phi_b = phi_b.subs(x, r * sym.cos(t)).subs(y, r * sym.sin(t))
    return sym.integrate(
        (sym.integrate(phi_a * phi_b * r, (r, 0, 1))), (t, 0, 2 * sym.pi)
    )
