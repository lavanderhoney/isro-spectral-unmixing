"""NumPy input and pickle-free cube archives."""
import json
from pathlib import Path

import numpy as np

from .cube import HyperspectralCube


def _read_archive(archive, key, axis, fields):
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
        for name in ("metadata", "georeference"):
            fields[name] = json.loads(archive[name].item())
    elif axis is None and key in ("den_refl_data", "refl_data"):
        axis = 0
    for name in ("wavelengths", "wavelength_unit", "bad_band_mask", "invalid_pixel_mask"):
        if name in names:
            value = archive[name]
            if name == "wavelength_unit":
                value = value.item()
            if name in fields and not np.array_equal(fields[name], value):
                raise ValueError(f"Conflicting {name} in archive and arguments")
            fields[name] = value
    return archive[key], axis


def load_cube(source, *, key=None, band_axis=None, **fields):
    """Load an array, NPY or NPZ. Pass cube metadata as keyword arguments."""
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
        band_axis = axes[0]
    if band_axis not in range(-3, 3):
        raise ValueError("band_axis must identify one of three axes")
    return HyperspectralCube(np.moveaxis(data, band_axis, -1), **fields)


def save_cube(cube, path):
    """Write a versioned NPZ with JSON metadata and no pickled arrays."""
    if Path(path).suffix != ".npz":
        raise ValueError("Use a .npz output path")
    arrays = dict(
        hsi_version=1, data=cube.data, bad_band_mask=cube.bad_band_mask,
        invalid_pixel_mask=cube.invalid_pixel_mask,
        metadata=json.dumps(cube.metadata, allow_nan=False),
        georeference=json.dumps(cube.georeference, allow_nan=False),
    )
    if cube.wavelengths is not None:
        arrays["wavelengths"] = cube.wavelengths
    if cube.wavelength_unit is not None:
        arrays["wavelength_unit"] = cube.wavelength_unit
    np.savez_compressed(path, **arrays)
