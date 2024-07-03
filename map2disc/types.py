"""Map2Disc types.

This module contains the types/classes/datastructures. Most are a grouping of related numpy arrays.
"""

# === IMPORTS === #

from collections import namedtuple
from dataclasses import dataclass

import numpy as np

# === TYPES === #


Domain = namedtuple(
    "Domain",
    (
        "bbox",
        "bbox_border",
        "grid",
        "interior",
        "exterior",
        "interior_mask",
        "exterior_mask",
    ),
)


Dipoles = namedtuple(
    "Dipoles",
    (
        "xi",
        "eta",
    ),
)


@dataclass
class Coordinates:
    xi: np.ndarray
    eta: np.ndarray
    xi_dx: np.ndarray | None = None
    xi_dy: np.ndarray | None = None
    eta_dx: np.ndarray | None = None
    eta_dy: np.ndarray | None = None

    @property
    def Jac(self):
        return self.xi_dx * self.eta_dy - self.xi_dy * self.eta_dx

    @property
    def rho(self):
        return np.sqrt(self.xi**2 + self.eta**2)

    @property
    def rho_dx(self):
        return self.xi / self.rho * self.xi_dx + self.eta / self.rho * self.eta_dx

    @property
    def rho_dy(self):
        return self.xi / self.rho * self.xi_dy + self.eta / self.rho * self.eta_dy

    @property
    def theta(self):
        return np.arctan2(self.eta, self.xi)

    @property
    def theta_dx(self):
        return (
            -self.eta / self.rho**2 * self.xi_dx + self.xi / self.rho**2 * self.eta_dx
        )

    @property
    def theta_dy(self):
        return (
            -self.eta / self.rho**2 * self.xi_dy + self.xi / self.rho**2 * self.eta_dy
        )

    def flatten(self):
        """Flatten the underlying numpy arrays. Returns a new instance of Coordinates."""
        return self.__class__(
            self.xi.flatten(),
            self.eta.flatten(),
            self.xi_dx.flatten() if self.xi_dx is not None else None,
            self.xi_dy.flatten() if self.xi_dy is not None else None,
            self.eta_dx.flatten() if self.eta_dx is not None else None,
            self.eta_dy.flatten() if self.eta_dy is not None else None,
        )

    def reshape(self, shape: tuple[int, ...]):
        """Reshape the underlying numpy arrays. Returns a new instance of Coordinates."""
        return self.__class__(
            self.xi.reshape(shape),
            self.eta.reshape(shape),
            self.xi_dx.reshape(shape) if self.xi_dx is not None else None,
            self.xi_dy.reshape(shape) if self.xi_dy is not None else None,
            self.eta_dx.reshape(shape) if self.eta_dx is not None else None,
            self.eta_dy.reshape(shape) if self.eta_dy is not None else None,
        )

    def __getitem__(self, key):
        """Index the underlying numpy arrays. Returns a new instance of Coordinates."""
        return self.__class__(
            self.xi[key],
            self.eta[key],
            self.xi_dx[key] if self.xi_dx is not None else None,
            self.xi_dy[key] if self.xi_dy is not None else None,
            self.eta_dx[key] if self.eta_dx is not None else None,
            self.eta_dy[key] if self.eta_dy is not None else None,
        )

    def __sub__(self, other):
        """Subtract the underlying numpy arrays. Returns a new instance of Coordinates."""
        return self.__class__(
            self.xi - other.xi,
            self.eta - other.eta,
            (
                self.xi_dx - other.xi_dx
                if self.xi_dx is not None and other.xi_dx is not None
                else None
            ),
            (
                self.xi_dy - other.xi_dy
                if self.xi_dy is not None and other.xi_dy is not None
                else None
            ),
            (
                self.eta_dx - other.eta_dx
                if self.eta_dx is not None and other.eta_dx is not None
                else None
            ),
            (
                self.eta_dy - other.eta_dy
                if self.eta_dy is not None and other.eta_dy is not None
                else None
            ),
        )

    def __add__(self, other):
        """Add the underlying numpy arrays. Returns a new instance of Coordinates."""
        return self.__class__(
            self.xi + other.xi,
            self.eta + other.eta,
            (
                self.xi_dx + other.xi_dx
                if self.xi_dx is not None and other.xi_dx is not None
                else None
            ),
            (
                self.xi_dy + other.xi_dy
                if self.xi_dy is not None and other.xi_dy is not None
                else None
            ),
            (
                self.eta_dx + other.eta_dx
                if self.eta_dx is not None and other.eta_dx is not None
                else None
            ),
            (
                self.eta_dy + other.eta_dy
                if self.eta_dy is not None and other.eta_dy is not None
                else None
            ),
        )
