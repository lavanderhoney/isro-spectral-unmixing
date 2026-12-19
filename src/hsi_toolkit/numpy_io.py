"""NumPy input and pickle-free cube archives."""
import json
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

from .cube import HyperspectralCube
from .types import (
    BandAxis, BandMaskInput, CubeFields, CubeSource, FilePath, GridInput,
    Metadata, PixelMaskInput, RealArray, WavelengthGrid, WavelengthUnit,
)


def _read_archive(
    archive: np.lib.npyio.NpzFile, key: str | None, axis: BandAxis | None,
    fields: CubeFields,
) -> tuple[RealArray, BandAxis | None]:
    # Inspect names only. SAMSON's separate object-valued gt must never be loaded.
    names = set(archive.files)
    if key is None:
        candidates = names.intersection({"data", "cube", "den_refl_data", "refl_data"})
        if len(candidates) != 1:
            raise ValueError("Specify key= to select one NPZ data array")
        key = candidates.pop()
    if key not in names:
        raise ValueError(f"No array named {key!r}")
    if "hsi_version" in names:
        if archive["hsi_version"].item() != 1 or key != "data" or axis not in (None, 2, -1):
            raise ValueError("Expected version 1 toolkit archive with bands last")
        axis = 2
        fields["metadata"] = json.loads(archive["metadata"].item())
        fields["georeference"] = json.loads(archive["georeference"].item())
    elif axis is None and key in ("den_refl_data", "refl_data"):
        axis = 0
    stored: dict[str, object] = {}
    for name in ("wavelengths", "wavelength_unit", "bad_band_mask", "invalid_pixel_mask"):
        if name in names:
            value = archive[name]
            if name == "wavelength_unit":
                value = value.item()
            if name in fields and not np.array_equal(fields.get(name), value):
                raise ValueError(f"Conflicting {name} in archive and arguments")
            stored[name] = value
    # Only the four recognized keys cross this untyped archive boundary.
    fields.update(cast(CubeFields, stored))
    return archive[key], axis


def load_cube(
    source: CubeSource, *, key: str | None = None,
    band_axis: BandAxis | None = None,
    wavelengths: GridInput | None = None,
    wavelength_unit: WavelengthUnit | None = None,
    bad_band_mask: BandMaskInput | None = None,
    invalid_pixel_mask: PixelMaskInput | None = None,
    metadata: Metadata | None = None,
    georeference: Metadata | None = None,
) -> HyperspectralCube:
    """Load an array, NPY or NPZ. Pass cube metadata as keyword arguments."""
    fields: CubeFields = {"metadata": {} if metadata is None else metadata,
                          "georeference": georeference}
    if wavelengths is not None:
        fields["wavelengths"] = wavelengths
    if wavelength_unit is not None:
        fields["wavelength_unit"] = wavelength_unit
    if bad_band_mask is not None:
        fields["bad_band_mask"] = bad_band_mask
    if invalid_pixel_mask is not None:
        fields["invalid_pixel_mask"] = invalid_pixel_mask
    if isinstance(source, np.ndarray):
        data = source
    else:
        loaded = np.load(source, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded:
                data, band_axis = _read_archive(loaded, key, band_axis, fields)
            key = None
        else:
            data = loaded
    if key is not None:
        raise ValueError("key is only valid for NPZ archives")
    if data.ndim != 3:
        raise ValueError("Expected three dimensions")
    if band_axis is None:
        grid = np.asarray(fields.get("wavelengths"))
        axes = [i for i, size in enumerate(data.shape) if grid.shape == (size,)]
        if len(axes) != 1:
            raise ValueError("Specify band_axis for data without an unambiguous grid")
        band_axis = cast(BandAxis, axes[0])
    if band_axis not in range(-3, 3):
        raise ValueError("band_axis must identify one of three axes")
    return HyperspectralCube(np.moveaxis(data, band_axis, -1), **fields)


class _GridFields(TypedDict, total=False):
    wavelengths: WavelengthGrid
    wavelength_unit: WavelengthUnit


def save_cube(cube: HyperspectralCube, path: FilePath) -> None:
    """Write a versioned NPZ with JSON metadata and no pickled arrays."""
    if Path(path).suffix != ".npz":
        raise ValueError("Use a .npz output path")
    grid: _GridFields = {}
    if cube.wavelengths is not None:
        grid["wavelengths"] = cube.wavelengths
    if cube.wavelength_unit is not None:
        grid["wavelength_unit"] = cube.wavelength_unit
    np.savez_compressed(
        path, hsi_version=1, data=cube.data, bad_band_mask=cube.bad_band_mask,
        invalid_pixel_mask=cube.invalid_pixel_mask,
        metadata=json.dumps(cube.metadata, allow_nan=False),
        georeference=json.dumps(cube.georeference, allow_nan=False),
        **grid,
    )
