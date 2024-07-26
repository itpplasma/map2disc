"""Tests for the Zernike polynomial classes in the `zernike` module."""

import pytest
import numpy as np
import sympy as sym

from map2disc.zernike import (
    ZernikeBase,
    FastZernikeBase,
    ContainerZernikeBase,
    ZernikePolynomial,
    FastZernikePolynomial,
    SymbolicZernikePolynomial,
    disc_integral,
)

# === Fixtures === #


@pytest.fixture(autouse=True)
def disable_cache(tmp_path):
    """
    Disable Symbolic-Zernike-Polynomial caching.

    Setting the cache path to a temporary directory results in a ~10x speedup of the whole test suite.
    Saving and loading the cache during ContainerZernikeBase takes up to 10s.
    """
    SymbolicZernikePolynomial.cache_enabled = False
    SymbolicZernikePolynomial.cache_path = (
        tmp_path / SymbolicZernikePolynomial.cache_path.name
    )


@pytest.fixture(
    params=[FastZernikePolynomial, SymbolicZernikePolynomial],
    ids=["num", "sym"],
)
def Poly(request):
    return request.param


params_poly = [(0, 0), (1, 1), (3, 3), (3, -3), (8, 4), (8, -4), (8, 0)]
params_poly_invalid = [(3, 2), (3, -2), (8, 5), (8, -5), (4, 6), (4, -6)]


@pytest.fixture(params=params_poly, ids=[f"{l},{m}" for l, m in params_poly])
def lm(request):
    return request.param


@pytest.fixture()
def poly(Poly, lm):
    poly = Poly(*lm)
    assert (poly.l, poly.m) == lm
    return poly


@pytest.fixture(
    scope="module",
    params=[
        FastZernikeBase,
        ContainerZernikeBase,
        lambda *args, **kwargs: ContainerZernikeBase(
            *args, **kwargs, PolynomialClass="sympy"
        ),
    ],
    ids=["opt", "num", "sym"],
)
def Base(request):
    return request.param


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
def base(Base, request):
    base = Base(*request.param)
    assert (base.L, base.M, base.indexing) == request.param
    return base


# === Polynomial === #


def test_poly_init(poly):
    assert isinstance(poly, ZernikePolynomial)


@pytest.mark.parametrize(
    "l, m", params_poly_invalid, ids=[f"{l},{m}" for l, m in params_poly_invalid]
)
def test_poly_invalid(Poly, l, m):
    """Check the invalid inputs for the Zernike polynomials"""
    with pytest.raises(ValueError):
        poly = Poly(l, m)


def test_poly_symbolic(lm):
    """Check the symbolic expressions"""
    poly = SymbolicZernikePolynomial(*lm)
    assert isinstance(poly.symbolic, sym.Expr)
    if poly.l == 0:
        assert len(poly.symbolic.free_symbols) == 0
    elif (poly.l, poly.m) == (1, 1):
        assert poly.symbolic.free_symbols == {poly.x}
    elif (poly.l, poly.m) == (1, -1):
        assert poly.symbolic.free_symbols == {poly.y}
    else:
        assert poly.symbolic.free_symbols == {poly.x, poly.y}


def test_poly_norm(lm):
    """Check the L2 norm (?) on the unit disc"""
    poly = SymbolicZernikePolynomial(*lm)
    assert isinstance(poly.norm2, float)
    assert np.isclose(float(poly.symbolic_norm2), poly.norm2)
    assert disc_integral(poly.symbolic, poly.symbolic, coords="xy").equals(
        poly.symbolic_norm2
    )


def test_poly_eval_scalar(poly):
    n = 10
    x, y = np.random.random((2, n))
    r, t = np.sqrt(x**2 + y**2), np.arctan2(y, x)
    for i in range(n):
        res_xy = poly.eval_xy(x[i], y[i])
        res_rt = poly.eval_rt(r[i], t[i])
        assert type(res_xy) is float
        assert type(res_rt) is float
        assert abs(res_xy - res_rt) < 1e-12
        if isinstance(poly, SymbolicZernikePolynomial):
            res_sym_xy = poly.eval_xy_sym(x[i], y[i])
            assert type(res_sym_xy) is float
            assert abs(res_xy - res_sym_xy) < 1e-12
        elif isinstance(poly, FastZernikePolynomial):
            res_opt = poly._eval_r(r[i]) * poly._eval_t(t[i])
            assert isinstance(res_opt, np.floating)
            assert abs(res_xy - res_opt) < 1e-12


@pytest.mark.parametrize(
    "xy",
    [np.random.random((2, 10)), np.random.random((2, 10, 12))],
    ids=["10", "10x12"],
)
def test_poly_eval_array(poly, xy):
    x, y = xy
    r, t = np.sqrt(x**2 + y**2), np.arctan2(y, x)
    assert poly.eval_xy(x, y).shape == x.shape
    assert poly.eval_xy(x, y).dtype == float
    assert np.allclose(poly.eval_xy(x, y), poly.eval_rt(r, t))


def test_poly_cache():
    SymbolicZernikePolynomial.cache_enabled = True
    poly1 = SymbolicZernikePolynomial(3, 3)
    assert poly1 in SymbolicZernikePolynomial._cache.values()
    poly2 = SymbolicZernikePolynomial(3, 3)
    assert poly1 is poly2


def test_poly_nocache():
    # ZernikePolynomial.cache_enabled = False  # default
    if (3, 3) in SymbolicZernikePolynomial._cache:
        del SymbolicZernikePolynomial._cache[3, 3]
    poly1 = SymbolicZernikePolynomial(3, 3)
    assert poly1 not in SymbolicZernikePolynomial._cache.values()
    poly2 = SymbolicZernikePolynomial(3, 3)
    assert poly1 is not poly2
    assert poly1 == poly2


def test_poly_cache_save():
    SymbolicZernikePolynomial.cache_enabled = True
    poly1 = SymbolicZernikePolynomial(3, 3)
    assert poly1 in SymbolicZernikePolynomial._cache.values()
    SymbolicZernikePolynomial.save_cache()
    del SymbolicZernikePolynomial._cache[3, 3]
    SymbolicZernikePolynomial.load_cache()
    poly2 = SymbolicZernikePolynomial._cache[3, 3]
    poly3 = SymbolicZernikePolynomial(3, 3)
    assert poly1 is not poly2
    assert poly1 == poly2
    assert poly2 is poly3
    SymbolicZernikePolynomial.clear_cache()


# === Base === #


# @pytest.mark.parametrize("Base", [FastZernikeBase, ContainerZernikeBase], ids=["opt", "num"])
@pytest.mark.parametrize(
    "args", params_base, ids=[f"{L},{M},{idx}" for L, M, idx in params_base]
)
def test_base_fast_init(Base, args):
    import time

    t0 = time.time()
    base = Base(*args)
    t1 = time.time()
    assert t1 - t0 < 1.0


def test_base_slow_init():
    import time

    t0 = time.time()
    base = ContainerZernikeBase(10, 10, "ansi", "sympy")
    t1 = time.time()
    assert 2.0 < t1 - t0 < 10.0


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
            k += 1
    assert len(base) == k
    assert k == base.size
    ls, ms = zip(*base.keys())
    assert base.L == max(ls)
    assert base.M == max(map(abs, ms))


def test_base_orthogonality():
    base1 = ContainerZernikeBase(3, 3, "ansi", "sympy")
    base2 = ContainerZernikeBase(3, 3, "ansi", "sympy")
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


def test_base_noargs(Base):
    with pytest.raises(TypeError):
        base = Base()


@pytest.mark.parametrize("l, m, idx", params_base_invalid)
def test_base_invalid_args(Base, l, m, idx):
    with pytest.raises(ValueError):
        base = Base(l, m, idx)


@pytest.mark.parametrize(
    "kwargs, L, M, idx",
    params_base_defaults,
    ids=[f"{L},{M},{idx}" for kwargs, L, M, idx in params_base_defaults],
)
def test_base_defaults(Base, kwargs, L, M, idx):
    base = Base(**kwargs)
    assert (base.L, base.M, base.indexing) == (L, M, idx)


@pytest.mark.parametrize(
    "xy",
    [np.random.random((2, 10)), np.random.random((2, 10, 12))],
    ids=["10", "10x12"],
)
def test_base_eval(base, xy):
    x, y = xy
    r, t = np.sqrt(x**2 + y**2), np.arctan2(y, x)
    assert base.eval_xy(x, y).shape == (*x.shape, base.size)
    assert np.allclose(base.eval_xy(x, y), base.eval_rt(r, t))


def test_base_eval_all(base):
    r, t = np.linspace(0.0, 1.0, 5), np.linspace(-np.pi, np.pi, 5, endpoint=False)
    rg, tg = np.meshgrid(r, t, indexing="ij")
    xg, yg = rg * np.cos(tg), rg * np.sin(tg)
    res_xy = base.eval_xy(xg, yg)
    res_rt = base.eval_rt(rg, tg)
    assert np.allclose(res_xy, res_rt)
    if isinstance(base, FastZernikeBase):
        res_rt_1d = base.eval_rt_1d(r, t)
        assert np.allclose(res_rt_1d, res_rt)


def test_base_eval_grad_all(base):
    r, t = np.linspace(0.02, 1.0, 4), np.linspace(0, 2 * np.pi, 6, endpoint=False)
    rg, tg = np.meshgrid(r, t, indexing="ij")
    xg, yg = rg * np.cos(tg), rg * np.sin(tg)
    try:
        res_dx_xy, res_dy_xy = base.eval_grad_xy(xg, yg)
        res_dx_rt, res_dy_rt = base.eval_grad_rt(rg, tg)
    except NotImplementedError:
        pytest.xfail(f"'eval_grad' not implemented for {base!r}")
    assert np.allclose(res_dx_xy, res_dx_rt)
    assert np.allclose(res_dy_xy, res_dy_rt)
    if isinstance(base, FastZernikeBase):
        res_dx_1d, res_dy_1d = base.eval_grad_rt_1d(r, t)
        assert np.allclose(res_dx_rt, res_dx_1d)
        assert np.allclose(res_dy_rt, res_dy_1d)


def test_base_iter(base):
    assert base.size == len([(l, m) for l, m in base])
    assert base.size == len([(l, m) for l, m in base.keys()])
    if isinstance(base, ContainerZernikeBase):
        assert base.size == len([poly for poly in base.values()])
        assert base.size == len([(l, m, poly) for (l, m), poly in base.items()])
        assert all(isinstance(poly, ZernikePolynomial) for poly in base.values())


def test_base_IP():
    base = FastZernikeBase(3)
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
