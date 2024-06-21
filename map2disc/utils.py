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
