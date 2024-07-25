"""map2disc utility module"""

# === IMPORTS === #

from typing import TypeVar, Sequence, Callable

import numpy as np

# === TYPE VARIABLES === #

floats = TypeVar("floats", float, Sequence[float])

# === CONSTANTS === #

SHAPES = dict(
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
)

# === FUNCTIONS === #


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


def arclength_transform(boundary):
    """Return a callable transform which transforms the angle parameter to a 2π periodic arclength."""
    # I don't think boundary.speed is what we need. It looks close though.
    x, y = boundary.x, boundary.y
    dx = np.diff(x, append=x[0])
    dy = np.diff(y, append=y[0])
    dz = np.sqrt(dx**2 + dy**2)
    length = np.sum(dz)
    norm_arclength = np.concatenate(
        [[0], np.cumsum(dz)[:-1] * 2 * np.pi / length, [2 * np.pi]]
    )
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
    ax.contour(x, y, theta_pos, **kwargs)
    ax.contour(x, y, theta_neg, **kwargs)
