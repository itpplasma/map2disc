"""Map2Disc - Mapping arbitrary 2D domains to the unit disk"""

from . import map, core, zernike, types, utils
from ._version import __version__, __version_tuple__

from .map import BoundaryConformingMapping as BCM

__all__ = [map, core, zernike, types, utils, BCM, __version__, __version_tuple__]
