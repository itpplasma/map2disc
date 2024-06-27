"""Tests for the Zernike polynomial classes in the `zernike` module."""

"""=== Desired behavior ===

    base = zernike.Base(l_max=8, m_max=3, indexing="ansi")
    base[8, 3] # -> poly object with l=8, m=3
    base[12] # -> poly object #12, k=12
    base[8, 3].symbolic # -> sympy
    base[8, 3].eval()  # -> pass through to lambdify
    base[8, 3].eval_symb()
    base[8, 3].norm
    # base[8, 3].coeffs
    base.save # / to json / serialize
    base.symbolic # -> list[sympy obj]
    base.evals # -> list[lambda]
    base.eval() # -> matrix[numpy]
    base.eval_with_coef
    base.eval_symb # -> matrix[numpy]
    base.norm # -> array[numpy]

    base.interpolation_points # property (looks like an attribute, is actually a method) -> np.array
    base.get_interpolation_points()
    base.get_quadrature(accuracy) # (np.array points, np.array weights)
    # base.interpolate(f: Callable)
    base.interpolate(f_IP) # -> coefficients
    base.project(f_GP, qp, qw, linear_constraint)

    base.project(interior: Callable, boundary: Callable, accuracy)
    base.project(interior: Callable, accuracy)

    bp = base.boundary_points
    qp, qw = base.get_quadrature(accuracy)
    base.project_on_quadrature(f(qp), f(bp), qp, qw, bp)
    base.project_on_quadrature(f(qp), qp, qw)
    base[7, 3].project_on_quadrature(f(qp), qp, qw)
    # advantage: decoupled, explicit

    # === Result ===
    # => ZernikeBase object = fancy dictionary with methods
    #   - fixed! only parameters for methods and initialization, no state changes!
    # => ZernikePolynomial object = struct of sympy/lambda/coefficients + methods

"""

import pytest
import numpy as np
import sympy as sym

from map2disc.zernike import ZernikeBase, ZernikePolynomial, disc_integral

# === Fixtures === #

params_poly = [(3, 3), (3, -3), (8, 4), (8, -4), (8, 0)]
params_poly_invalid = [(3, 2), (3, -2), (8, 5), (8, -5), (4, 6), (4, -6)]


@pytest.fixture(
    scope="module", params=params_poly, ids=[f"{l},{m}" for l, m in params_poly]
)
def poly(request):
    poly = ZernikePolynomial(*request.param)
    assert (poly.l, poly.m) == request.param
    return poly


params_base = [(3, 3, "ansi"), (8, 3, "ansi"), (8, 3, "fringe")]
params_base_invalid = [(3, 3, "fringe")]


@pytest.fixture(
    scope="module",
    params=params_base,
    ids=[f"{L},{M},{idx[0]}" for L, M, idx in params_base],
)
def base(request):
    base = ZernikeBase(*request.param)
    assert (base.L, base.M, base.indexing) == request.param
    return base


# === Polynomial === #


@pytest.mark.parametrize(
    "l, m", params_poly_invalid, ids=[f"{l},{m}" for l, m in params_poly_invalid]
)
def test_poly_invalid(l, m):
    """Check the invalid inputs for the Zernike polynomials"""
    with pytest.raises(ValueError):
        poly = ZernikePolynomial(l, m)


def test_poly_symbolic(poly):
    """Check the symbolic expressions"""
    from map2disc.zernike import x, y

    assert isinstance(poly.symbolic, sym.Expr)
    assert poly.symbolic.free_symbols == {x, y}


def test_poly_symbolic_rt(poly):
    """Check the symbolic expressions in radial coordinates"""
    from map2disc.zernike import r, t

    assert isinstance(poly.symbolic_rt, sym.Expr)
    if poly.m == 0:
        assert poly.symbolic_rt.free_symbols == {r}
    else:
        assert poly.symbolic_rt.free_symbols == {r, t}


def test_poly_norm(poly):
    """Check the L2 norm (?) on the unit disc"""
    assert isinstance(poly.norm2, float)
    assert np.isclose(float(poly.symbolic_norm2), poly.norm2)
    assert disc_integral(poly.symbolic, poly.symbolic, coords="xy").equals(
        poly.symbolic_norm2
    )


def test_poly_eval(poly):
    n = 10
    x, y = np.random.random((2, n))
    for i in range(n):
        assert abs(poly.eval(x[i], y[i]) - poly.eval_sym(x[i], y[i])) < 1e-10
        assert type(poly.eval(x[i], y[i])) is np.float64
        assert type(poly.eval(float(x[i]), float(y[i]))) is float
        assert type(poly.eval_sym(x[i], y[i])) is sym.Float
    assert np.allclose(poly.eval(x, y), poly.eval_sym(x, y))
    assert poly.eval(x, y).shape == x.shape


# def test_poly_coef(poly):

# === Base === #


def test_base_contents(base):
    k = 0
    for l in range(base.L + 1):
        for m in range(-l, l + 1, 2):
            if abs(m) > base.M:
                continue
            if base.indexing == "fringe" and l + abs(m) > base.L:
                continue
            assert (l, m) in base
            assert k in base
            poly = ZernikePolynomial(l, m)
            assert poly in base
            assert poly == base[l, m]
            assert poly == base[k]
            k += 1
    assert len(base) == k
    assert k == base.size
    ls, ms = zip(*base.keys())
    assert base.L == max(ls)
    assert base.M == max(map(abs, ms))


def test_base_orthogonality():
    base1 = ZernikeBase(3, 3, "ansi")
    base2 = ZernikeBase(3, 3, "ansi")
    assert base1 == base2
    for k1 in range(base1.size):
        for k2 in range(k1 + 1):
            if k1 == k2:
                assert base1[k1] == base2[k2]
                assert not disc_integral(
                    base1[k1].symbolic, base2[k2].symbolic, "xy"
                ).is_zero
            else:
                assert base1[k1] != base2[k2]
                assert disc_integral(
                    base1[k1].symbolic, base2[k2].symbolic, "xy"
                ).is_zero


@pytest.mark.parametrize("l, m, idx", params_base_invalid)
def test_base_invalid(l, m, idx):
    with pytest.raises(ValueError):
        base = ZernikeBase(l, m, idx)


def test_base_eval(base):
    n = 10
    x, y = np.random.random((2, n))
    for i in range(n):
        assert np.all(abs(base.eval(x[i], y[i]) - base.eval_sym(x[i], y[i])) < 1e-10)
    assert np.allclose(base.eval(x, y), base.eval_sym(x, y))
    assert base.eval(x, y).shape == (base.size, n)


def test_base_iter(base):
    assert base.size == len([(l, m) for l, m in base])
    assert base.size == len([(l, m) for l, m in base.keys()])
    assert base.size == len([poly for poly in base.values()])
    assert base.size == len([(l, m, poly) for (l, m), poly in base.items()])
