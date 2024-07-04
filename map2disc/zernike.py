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

# globals

_polys = {}


class ZernikeBase(Mapping, Sequence):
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
        """Evaluate the Zernike polynomials at the given cartesian coordinates."""
        x, y = np.broadcast_arrays(x, y)
        out = np.empty((*x.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            out[..., k] = poly.eval(x, y)
        return out

    def eval_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike polynomials symbolically at the given cartesian coordinates."""
        x, y = np.broadcast_arrays(x, y)
        out = np.empty((*x.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            out[..., k] = poly.eval_sym(x, y)
        return out

    def eval_rt(self, r: float | np.ndarray, t: float | np.ndarray):
        """Evaluate the Zernike polynomials at the given polar coordinates."""
        r, t = np.broadcast_arrays(r, t)
        x, y = r * np.cos(t), r * np.sin(t)
        return self.eval(x, y)

    def eval_grad(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the gradient of the Zernike polynomials at the given cartesian coordinates."""
        x, y = np.broadcast_arrays(x, y)
        dx = np.empty((*x.shape, self.size), dtype=float)
        dy = np.empty((*x.shape, self.size), dtype=float)
        for k, poly in enumerate(self.values()):
            dx[..., k], dy[..., k] = poly.eval_grad(x, y)
        return dx, dy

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

    x, y, r, t = symbols = sym.symbols("x y r t", real=True)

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
        # with caching
        if (l, m, 0, 0) in _polys:
            self.symbolic = sym.sympify(
                _polys[l, m, 0, 0], locals={"x": self.x, "y": self.y}
            )
        if (l, m, 1, 0) in _polys:
            self.dx_symbolic = sym.sympify(
                _polys[l, m, 1, 0], locals={"x": self.x, "y": self.y}
            )
        if (l, m, 0, 1) in _polys:
            self.dy_symbolic = sym.sympify(
                _polys[l, m, 0, 1], locals={"x": self.x, "y": self.y}
            )
        else:
            symbolic_rt = self._polynomial_rt(l, m)
            self.symbolic = sym.horner(
                self._polynomial_rt_to_xy(symbolic_rt)
            )  # horner sorting for fast /accurate lambdify to numpy
            self.dx_symbolic = sym.horner(sym.diff(self.symbolic, self.x))
            self.dy_symbolic = sym.horner(sym.diff(self.symbolic, self.y))
            _polys[l, m, 0, 0] = str(self.symbolic)  # save to cache
            _polys[l, m, 1, 0] = str(self.dx_symbolic)
            _polys[l, m, 0, 1] = str(self.dy_symbolic)

        self._eval = sym.lambdify((self.x, self.y), self.symbolic, "numpy")
        self._eval_dx = sym.lambdify((self.x, self.y), self.dx_symbolic, "numpy")
        self._eval_dy = sym.lambdify((self.x, self.y), self.dy_symbolic, "numpy")

        # --- square of the L2 norm --- #
        divisor = (l + 1) * (1 + 1 * (m != 0))
        self.symbolic_norm2 = sym.pi / divisor
        self.norm2 = np.pi / divisor

    def eval(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial."""
        x, y = np.broadcast_arrays(x, y)
        out = self._eval(x, y)
        out = np.broadcast_to(out, x.shape)
        if issubclass(out.dtype.type, np.integer):
            out = out.astype(float)
        if out.size == 1:
            return out.item()
        return out

    def eval_sym(self, x: float | np.ndarray, y: float | np.ndarray):
        """Evaluate the Zernike Polynomial symbolically."""
        x, y = np.broadcast_arrays(x, y)
        out = np.empty(x.size, dtype=float)

        for i, (xi, yi) in enumerate(zip(x.flatten(), y.flatten())):
            out[i] = self.symbolic.evalf(subs={self.x: xi, self.y: yi})

        out = out.reshape(x.shape)
        if out.size == 1:
            return out.item()
        return out

    def eval_grad(self, x: float | np.ndarray, y: float | np.ndarray):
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

    def __eq__(self, other):
        """Equality operator for Zernike Polynomials."""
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


def _save_cache(path="zernike_base_cached.json"):
    """
    Dictionary of Zernike polynomial base, with polynomiall basis functions phi_ml(x,y) and each with its norm^2.
    exported to json
    each polynomial basis function has a key being the index
    * `'(l,m)'` as a list
    * `norm2` (diagonal entry of the mass matrix) as a str expression (can be put into sympify)
    * the polynomial in x,y as a str expression (can be put into sympify)
           })
    """
    import json

    poly_list = []
    for (l, m, dx, dy), zpoly in _polys.items():
        # test
        # expr=sym.sympify(str(zpoly.symbolic), locals={"x":zpoly.x,"y":zpoly.y})
        # assert (sym.simplify(expr-zpoly.symbolic)).is_zero
        poly_list.append({"(l,m,dx,dy)": [l, m, dx, dy], "poly": str(zpoly)})
    with open(path, "w") as f:
        json.dump(poly_list, f, indent=2)


def _load_cache(path="zernike_base_cached.json"):
    import json

    with open(path, "r") as f:
        poly_list = json.load(f)
    for zpoly in poly_list:

        l, m, dx, dy = zpoly["(l,m,dx,dy)"]
        _polys[l, m, dx, dy] = zpoly["poly"]
