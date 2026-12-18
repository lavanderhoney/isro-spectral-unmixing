"""Hyperspectral image analysis toolkit."""
from importlib.metadata import version as _version

from .cube import HyperspectralCube
from .numpy_io import load_cube, save_cube

__version__ = _version("hsi-toolkit")
__all__ = ["HyperspectralCube", "load_cube", "save_cube", "__version__"]
