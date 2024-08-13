"""map2disc utility module"""

# === IMPORTS === #

from typing import TypeVar, Sequence, Callable
import mpmath as mp

import numpy as np

# === TYPE VARIABLES === #

floats = TypeVar("floats", float, Sequence[float])

# === CONSTANTS === #

FOURIER_SHAPES = dict(
    wide_bean=dict(xc=[0.0, 1.0, 1.0], ys=[0.0, 4.0, 0.3]),
    narrow_bean=dict(xc=[0.0, 0.4, 1.0], ys=[0.0, 4.0, 0.3]),
    tecchiolli_circular=dict(xc=[2.0, 1.0], ys=[0.0, 1.0]),
    tecchiolli_bean=dict(xc=[1.0, 0.6, 0.8], ys=[0.0, 0.8, 0.1]),  # -> axis at 1.84
    s_shape=dict(
        xc=[0.0, 0.4, 0.0, -0.1],
        xs=[0.0, 0.0, 0.0, 0.6],
        yc=[0.0, 0.0, 0.0, -0.1],
        ys=[0.0, 4.0],
    ),
    wide_s_shape=dict(
        xc=[0.0, 0.6, 0.0, -0.1],
        xs=[0.0, 0.0, 0.0, 0.6],
        yc=[0.0, 0.0, 0.0, -0.1],
        ys=[0.0, 4.0],
    ),
    wide_s_shape_rot=dict(
        xc=[0.0, 0.0, 0.0, -0.1],
        xs=[0.0, -4.0, 0.0, 0.0],
        yc=[0.0, 0.6, 0.0, -0.1],
        ys=[0.0, 0.0, 0.0, -0.6],
    ),
    wide_s_shape_rot_shift=dict(
        xc=[4.5, 0.0, 0.0, -0.1],
        xs=[0.0, -4.0, 0.0, 0.0],
        yc=[1.2, 0.6, 0.0, -0.1],
        ys=[0.0, 0.0, 0.0, -0.6],
    ),
    pointed_5star=dict(
        xc=[0.0, 1.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, -0.05],
        ys=[0.0, 1.0, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0, -0.0, 0.05],
    ),
    boomerang=dict(
        xc=[2.0, 0.3, -0.3, 0.05],
        xs=[0.0, -0.1, -0.05, 0.02],
        yc=[1.0, 0.1, 0.4, 0.03],
        ys=[0.0, 0.2, 0.05, 0.04],
    ),
)

SPLINE_SHAPES = dict(
    worm=dict(
        cv=[
            [0.2, 0.8],
            [0.6, 0.9],
            [0.5, 0.4],
            [0.0, 0.4],
            [0.3, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.2, 0.4],
            [0.5, 0.6],
            [0.3, 0.6],
        ],
        degree=5,
    ),
)


# === FUNCTIONS === #


def star_curve(c: float) -> Callable[[floats], tuple[floats, floats]]:
    def star(t: floats) -> tuple[floats, floats]:
        return np.stack([np.cos(t) * (1 + c * np.cos(5 * t)), np.sin(t) * (1 + c * np.cos(5 * t))])

    return star


def fourier_curve(
    xc: Sequence = [], xs: Sequence = [], yc: Sequence = [], ys: Sequence = []
) -> Callable[[floats], tuple[floats, floats]]:
    """
    Return a curve function defined by the Fourier series with the given coefficients.

    Parameters
    ----------
    xc : optional
        The cosine coefficients of the x-coordinate.
    xs : optional
        The sine coefficients of the x-coordinate.
    yc : optional
        The cosine coefficients of the y-coordinate.
    ys : optional
        The sine coefficients of the y-coordinate.

    Returns
    -------
    A periodic curve to compute the x and y coordinates, given a parameter value with period 2π.
    """
    xc = np.asarray(xc, dtype=float)
    xs = np.asarray(xs, dtype=float)
    yc = np.asarray(yc, dtype=float)
    yc = np.asarray(yc, dtype=float)

    def curve(t: floats) -> tuple[floats, floats]:
        """
        A periodic curve to compute the x and y coordinates, given a parameter value with period 2π.

        Parameters
        ----------
        t
            The parameter value with period 2π.

        Returns
        -------
        The x and y coordinates of the curve.
        """
        x, y = 0 * t, 0 * t
        for m, c in enumerate(xc):
            x += c * np.cos(m * t)
        for m, c in enumerate(xs):
            x += c * np.sin(m * t)
        for m, c in enumerate(yc):
            y += c * np.cos(m * t)
        for m, c in enumerate(ys):
            y += c * np.sin(m * t)
        return x, y

    return curve


def spline_curve(cv: np.ndarray, degree: int) -> Callable[[floats], tuple[floats, floats]]:
    """
    Construct a curve function defined by a B-spline with the given control points.

    Parameters
    ----------
    cv
        The control points of the B-spline as an array of shape (N, 2).
    degree
        The degree of the B-spline.
    """
    from scipy.interpolate import BSpline

    cv = np.asarray(cv, dtype=float)
    if cv.ndim != 2 or cv.shape[1] != 2:
        raise ValueError("cv must be a 2D array with shape (N, 2).")

    # closed curve - periodic
    N = cv.shape[0]
    kv = np.arange(-degree, N + degree + 1)
    factor, fraction = divmod(N + degree + 1, N)
    cv = np.roll(np.concatenate((cv,) * factor + (cv[:fraction],)), -1, axis=0)
    degree = np.clip(degree, 1, degree)
    scale = N / (2 * np.pi)
    spline = BSpline(kv, cv, degree)

    def curve(t: floats) -> tuple[floats, floats]:
        return spline((t % (2 * np.pi)) * scale).T

    return curve


def conformal_map_ellipse(zz, a=1.5, b=1.0):
    """Analytical Conformal Map f: D → G

    where D is the unit disk and G is the ellipse with semi-axes a and b.

    sources:
        - https://math.stackexchange.com/questions/1668336/explicit-formula-for-conformal-map-from-ellipse-to-unit-disc-interior-to-interi
        - https://www.johndcook.com/blog/2022/11/27/conformal-map-ellipse/
        - and most importantly, not use elliptic functions from `scipy` but from `mpmath` https://mpmath.org/doc/current/functions/elliptic.html
    """
    c = np.sqrt(a**2 - b**2)
    q = ((a - b) / (a + b)) ** 2
    k = mp.kfrom(q=q)
    f = np.zeros_like(zz)
    for i, z in enumerate(zz.flat):
        f.flat[i] = c * mp.sin(
            np.pi / 2 * (mp.ellipf(mp.asin(k ** (-1 / 2) * z), k**2) / mp.ellipk(k**2))
        )
    return f


def conformal_map_ellipse_inv(zz, a=1.5, b=1.0):
    """Analytical Conformal Map g: G → D

    where D is the unit disk and G is the ellipse with semi-axes a and b.

    sources:
        - https://math.stackexchange.com/questions/1668336/explicit-formula-for-conformal-map-from-ellipse-to-unit-disc-interior-to-interi
        - https://www.johndcook.com/blog/2022/11/27/conformal-map-ellipse/
        - and most importantly, not use elliptic functions from `scipy` but from `mpmath` https://mpmath.org/doc/current/functions/elliptic.html
    """
    c = np.sqrt(a**2 - b**2)
    q = ((a - b) / (a + b)) ** 2
    k = mp.kfrom(q=q)

    f = np.zeros_like(zz)
    for i, z in enumerate(zz.flat):
        f.flat[i] = k**0.5 * mp.ellipfun(
            "sn", (2 / np.pi * mp.ellipk(k**2) * mp.asin(z / c)), k**2
        )
    return f


def nonconformal_map_rt(zz, zmin, zmax, r0=0.9, r1=1.5, t0=0.1 * np.pi, t1=0.35 * np.pi):
    """
    map incoming complex number $z=x+iy$ (x,y coordinates) to outgoing complex number $z=r\exp{it}$, (new x,y coordinates)
    with a bi-holomorphic mapping
    with $r=(r_0+(r_1-r_0)(y-y_{min})/(y_{max}-y_{min}))^2$ ,$t = t_0+(t_1-t_0)(x-x_{min})/(x_{max}-x_{min})$
    parameters:
    zz         : incoming $z=x+iy$ coordinates
    zmin, zmax : xmin+i*ymin, xmax+i*ymax
    r0, r1     : minimal and maximal radius >0
    t0, t1     : minimal and maximal angle  [-pi,pi]

    This is not a conformal map, and also not biholomorphic!
    """
    r = ((r1 - r0) * ((zz.imag - zmin.imag) / (zmax.imag - zmin.imag)) + r0) ** 2
    t = (t1 - t0) * (zz.real - zmin.real) / (zmax.real - zmin.real) + t0
    rt = r * np.exp(1j * t)
    return rt


def nonconformal_map_rt_inv(zz, zmin, zmax, r0=0.9, r1=1.5, t0=0.1 * np.pi, t1=0.35 * np.pi):
    """
    map incoming complex number $z=x+iy$ (x,y coordinates) to outgoing complex number $z=r\exp{it}$, (new x,y coordinates)
    with a bi-holomorphic mapping
    with $r=(r_0+(r_1-r_0)(y-y_{min})/(y_{max}-y_{min}))^2$ ,$t = t_0+(t_1-t_0)(x-x_{min})/(x_{max}-x_{min})$
    parameters:
    zz         : incoming $z=x+iy$ coordinates
    zmin, zmax : xmin+i*ymin, xmax+i*ymax
    r0, r1     : minimal and maximal radius >0
    t0, t1     : minimal and maximal angle  [-pi,pi]

    This is not a conformal map, and also not biholomorphic!
    """
    rt = zz
    r = np.abs(rt)
    t = np.angle(rt)
    x = (t - t0) * (zmax.real - zmin.real) / (t1 - t0) + zmin.real
    y = (np.sqrt(r) - r0) * (zmax.imag - zmin.imag) / (r1 - r0) + zmin.imag
    return x + 1j * y


def conf_ellipse_curve(a=1.5, b=1.0):
    def curve(t: floats) -> tuple[floats, floats]:
        z = np.exp(1j * t)
        f = conformal_map_ellipse(z, a, b)
        return f.real, f.imag

    return curve


def arclength_transform(boundary):
    """Return a callable transform which transforms the angle parameter to a 2π periodic arclength."""
    # I don't think boundary.speed is what we need. It looks close though.
    x, y = boundary.x, boundary.y
    dx = np.diff(x, append=x[0])
    dy = np.diff(y, append=y[0])
    dz = np.sqrt(dx**2 + dy**2)
    length = np.sum(dz)
    norm_arclength = np.concatenate([[0], np.cumsum(dz)[:-1] * 2 * np.pi / length, [2 * np.pi]])
    curve_param = np.concatenate([boundary.t, [2 * np.pi]])

    def transform(t: floats) -> floats:
        return np.interp(t, curve_param, norm_arclength)

    return transform


def fourier_interpolation(
    x: np.ndarray, y: np.ndarray
) -> Callable[[floats], tuple[floats, floats]]:
    """Construct a continuously differentiable curve by fourier interpolation of the given points."""
    if x.size != y.size:
        raise ValueError("x and y must have the same size.")
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D arrays.")
    if np.allclose(x[0], x[-1]) and np.allclose(y[0], y[-1]):
        # remove duplicate point at the 2π boundary
        x, y = x[:-1], y[:-1]
    xft = np.fft.rfft(x, norm="forward")
    yft = np.fft.rfft(y, norm="forward")
    xft[1:] *= 2
    yft[1:] *= 2

    def curve(t: floats) -> tuple[floats, floats]:
        """
        A periodic curve to compute the x and y coordinates, given a parameter value with period 2π.

        Parameters
        ----------
        t
            The parameter value with period 2π.

        Returns
        -------
        The x and y coordinates of the curve.
        """
        k, t = np.meshgrid(np.arange(xft.size), t)
        x = np.cos(k * t) @ xft.real + np.sin(k * t) @ xft.imag
        y = np.cos(k * t) @ yft.real + np.sin(k * t) @ yft.imag
        return x, y

    return curve


# === Plotting === #


def clean_axes(ax):
    """Remove spines and ticks from an axis."""
    for d in ["top", "right", "bottom", "left"]:
        ax.spines[d].set_visible(False)
    ax.set(
        xticks=[],
        yticks=[],
    )


def contour_theta(x, y, theta, ax=None, levels=12, colors="C0", **kwargs):
    """Plot contourlines of the theta angle with matplotlib.

    Plots the contourlines twice with a shift to avoid the discontinuity at 0.
    """
    # --- parse arguments --- #
    if isinstance(levels, int):
        levels = np.linspace(0, 2 * np.pi, levels, endpoint=False)
    kwargs = dict(levels=levels, colors=colors) | kwargs
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.gca()

    # --- modify theta --- #
    theta = theta % (2 * np.pi)
    delta = np.pi / levels.size
    # shift theta to be within [-delta, 2 * pi - delta]
    theta = (theta + delta) % (2 * np.pi) - delta
    theta_neg = theta.copy()
    theta_neg[theta > delta] = np.nan
    theta_pos = theta.copy()
    theta_pos[theta < delta] = np.nan

    # --- plot --- #
    c_pos = ax.contour(x, y, theta_pos, **kwargs)
    c_neg = ax.contour(x, y, theta_neg, **kwargs)
    return c_pos, c_neg
