"""Public domain types. Array dimensions are checked at the cube boundary."""
from os import PathLike
from typing import Any, Literal, NamedTuple, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

WavelengthUnit: TypeAlias = Literal["nm", "um", "µm"]
BandAxis: TypeAlias = Literal[-3, -2, -1, 0, 1, 2]
FilePath: TypeAlias = str | PathLike[str]
RealArray: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
CubeSource: TypeAlias = FilePath | RealArray
WavelengthGrid: TypeAlias = NDArray[np.float64]
GridInput: TypeAlias = RealArray | list[int] | list[float] | tuple[float, ...]
Mask: TypeAlias = NDArray[np.bool_]
BandMaskInput: TypeAlias = Mask | list[bool]
PixelMaskInput: TypeAlias = Mask | list[list[bool]]
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
Metadata: TypeAlias = dict[str, JsonValue]


class CubeFields(TypedDict, total=False):
    """Optional keyword arguments accepted by load_cube."""

    wavelengths: GridInput | None
    wavelength_unit: WavelengthUnit | None
    bad_band_mask: BandMaskInput | None
    invalid_pixel_mask: PixelMaskInput | None
    metadata: Metadata
    georeference: Metadata | None


class Spectra(NamedTuple):
    """Valid pixel spectra and their corresponding (row, column) indices."""

    values: RealArray
    coordinates: NDArray[np.intp]
