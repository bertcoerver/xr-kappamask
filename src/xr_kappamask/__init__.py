"""xr-kappamask: lazy, chunked KappaMask cloud masks for Sentinel-2 scenes in xarray."""

from importlib.metadata import version, PackageNotFoundError

from .core import (
    kappamask, subtiles, weights_path, fetch_weights, CLASSES, LEVELS, RESOLUTION,
    UNDEFINED, CLEAR, CLOUD_SHADOW, SEMI_TRANSPARENT, CLOUD, MISSING,
)
from .safe import open_safe, Scene

try:
    __version__ = version("xr-kappamask")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "kappamask",
    "open_safe",
    "Scene",
    "subtiles",
    "weights_path",
    "fetch_weights",
    "CLASSES",
    "LEVELS",
    "RESOLUTION",
    "UNDEFINED",
    "CLEAR",
    "CLOUD_SHADOW",
    "SEMI_TRANSPARENT",
    "CLOUD",
    "MISSING",
    "__version__",
]
