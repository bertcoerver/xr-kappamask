"""xr-kappamask package."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("xr-kappamask")
except PackageNotFoundError:
    __version__ = "unknown"
