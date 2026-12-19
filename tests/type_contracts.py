"""Static API contracts. Unused diagnostic expectations fail the type check."""
from typing import assert_type

from hsi_toolkit import HyperspectralCube, load_cube
from hsi_toolkit.types import Spectra, WavelengthGrid


def check_contracts() -> None:
    cube = load_cube("scene.npy", band_axis=0, wavelengths=[500, 600], wavelength_unit="nm")
    assert_type(cube, HyperspectralCube)
    assert_type(cube.spectra(), Spectra)
    assert_type(cube.wavelengths_nm(), WavelengthGrid)

    load_cube("scene.npy", band_axis=3)  # ty: ignore[invalid-argument-type]
    load_cube("scene.npy", wavelength_unit="kg")  # ty: ignore[invalid-argument-type]
    load_cube("scene.npy", wavelegths=[500])  # ty: ignore[unknown-argument]
