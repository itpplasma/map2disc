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

params_poly = [(0, 0), (1, 1), (3, 3), (3, -3), (8, 4), (8, -4), (8, 0)]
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
params_base_defaults = [
    (dict(L=3), 3, 3, "ansi"),
    (dict(L=3, indexing="fringe"), 3, 1, "fringe"),
]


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
    assert isinstance(poly.symbolic, sym.Expr)
    if poly.l == 0:
        assert len(poly.symbolic.free_symbols) == 0
    elif (poly.l, poly.m) == (1, 1):
        assert poly.symbolic.free_symbols == {poly.x}
    elif (poly.l, poly.m) == (1, -1):
        assert poly.symbolic.free_symbols == {poly.y}
    else:
        assert poly.symbolic.free_symbols == {poly.x, poly.y}


def test_poly_norm(poly):
    """Check the L2 norm (?) on the unit disc"""
    assert isinstance(poly.norm2, float)
    assert np.isclose(float(poly.symbolic_norm2), poly.norm2)
    assert disc_integral(poly.symbolic, poly.symbolic, coords="xy").equals(
        poly.symbolic_norm2
    )


def test_poly_eval_scalar(poly):
    n = 10
    x, y = np.random.random((2, n))
    r, t = np.sqrt(x**2+y**2),np.arctan2(y, x)
    for i in range(n):
        res_sym=poly.eval_sym(x[i], y[i])
        res_np = poly.eval(x[i], y[i])
        assert type(res_np) is float
        assert type(res_sym) is float
        assert type(poly.eval(float(x[i]), float(y[i]))) is float
        assert abs(res_np - res_sym) < 1e-12
        assert abs(poly._eval_r(r[i])*poly._eval_t(t[i]) - res_np) < 1e-12
        assert abs(poly.eval_rt(r[i], t[i]) - res_np) < 1e-12



@pytest.mark.parametrize(
    "xy",
    [np.random.random((2, 10)), np.random.random((2, 10, 12))],
    ids=["10", "10x12"],
)
def test_poly_eval_array(poly, xy):
    x, y = xy
    assert poly.eval(x, y).shape == x.shape
    assert poly.eval(x, y).dtype == float
    assert np.allclose(poly.eval(x, y), poly.eval_sym(x, y))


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


def test_base_invalid_args():
    with pytest.raises(TypeError):
        base = ZernikeBase()


@pytest.mark.parametrize("l, m, idx", params_base_invalid)
def test_base_invalid(l, m, idx):
    with pytest.raises(ValueError):
        base = ZernikeBase(l, m, idx)


@pytest.mark.parametrize("kwargs, L, M, idx", params_base_defaults)
def test_base_defaults(kwargs, L, M, idx):
    base = ZernikeBase(**kwargs)
    assert (base.L, base.M, base.indexing) == (L, M, idx)


@pytest.mark.parametrize(
    "xy",
    [np.random.random((2, 10)), np.random.random((2, 10, 12))],
    ids=["10", "10x12"],
)
def test_base_eval(base, xy):
    x, y = xy
    assert base.eval(x, y).shape == (*x.shape, base.size)
    assert np.allclose(base.eval(x, y), base.eval_sym(x, y))

def test_base_eval_all(base):
    r, t =np.linspace(0.01,1.,5),np.linspace(-np.pi,np.pi,5,endpoint=False)
    rg,tg = np.meshgrid(r,t, indexing="ij")
    xg, yg = rg*np.cos(tg), rg*np.sin(tg)
    res_sym=base.eval_sym(xg, yg)
    res_np = base.eval(xg, yg)
    assert np.allclose(res_np,res_sym)
    res_rt = base.eval_rt(rg,tg)
    assert np.allclose(res_rt,res_np)
    res_rt_1d = base.eval_rt_1d(r,t)
    assert np.allclose(res_rt_1d,res_rt)


def test_base_eval_grad_all(base):
    r, t =np.linspace(0.02,1.,4),np.linspace(0,2*np.pi,6,endpoint=False)
    rg,tg = np.meshgrid(r,t, indexing="ij")
    xg, yg = rg*np.cos(tg), rg*np.sin(tg)
    res_dx_sym, res_dy_sym=base.eval_grad_sym(xg, yg)
    res_dx_np, res_dy_np = base.eval_grad(xg, yg)
    assert np.allclose(res_dx_np,res_dx_sym)
    assert np.allclose(res_dy_np,res_dy_sym)
    res_dx_rt, res_dy_rt = base.eval_grad_rt(rg,tg)
    assert np.allclose(res_dx_rt,res_dx_np)
    assert np.allclose(res_dy_rt,res_dy_np)
    res_dx_rt, res_dy_rt = base.eval_grad_rt_1d(r,t)
    assert np.allclose(res_dx_rt,res_dx_np)
    assert np.allclose(res_dy_rt,res_dy_np)
    
    
def test_base_iter(base):
    assert base.size == len([(l, m) for l, m in base])
    assert base.size == len([(l, m) for l, m in base.keys()])
    assert base.size == len([poly for poly in base.values()])
    assert base.size == len([(l, m, poly) for (l, m), poly in base.items()])


def test_base_IP():
    base = ZernikeBase(3)
    r, t = base.interpolation_points_rt
    x, y = base.interpolation_points
    xi, yi = base.interpolation_points_interior
    tb = base.interpolation_points_boundary_t
    # flatten r, t
    r = [np.full_like(ti, ri) for ri, ti in zip(r, t)]
    r, t = np.concatenate(r), np.concatenate(t)
    assert np.allclose(r, np.sqrt(x**2 + y**2))
    assert np.allclose(t, np.arctan2(y, x) % (2 * np.pi))
    assert np.allclose(xi, x[2 * base.M + 1 :])
    assert np.allclose(yi, y[2 * base.M + 1 :])
    assert np.allclose(tb, np.linspace(0, 2 * np.pi, 2 * base.M + 1, endpoint=False))
