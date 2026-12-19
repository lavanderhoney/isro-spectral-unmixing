# HSI Toolkit

Load hyperspectral NumPy arrays and archives in row, column, band order.
This release handles processed cubes. Original IIRS calibration, analysis
algorithms and the interactive app are planned.

## Inspect an observation

```python
from hsi_toolkit import load_cube, save_cube

cube = load_cube("observation.npz", key="den_refl_data", wavelength_unit="nm")
print(cube.data.shape, cube.wavelengths_nm())
spectra, coordinates = cube.spectra()
row, column = coordinates[0]
save_cube(cube, "processed.npz")
restored = load_cube("processed.npz")
```

Supply a wavelength unit only when the source documents it. The example
expects an embedded wavelengths array in nanometers. The reader also accepts
a separate numeric vector via `wavelengths=`. Units may be nm, um or µm.
Without a grid or unit, use band indices. Physical wavelength lookup will
raise an error. Wavelengths must be positive, finite and distinct. The reader
keeps the supplied order and never guesses a replacement grid.

- Arrays and NPY files need `band_axis=` unless the grid matches exactly one axis.
- Legacy NPZ keys `den_refl_data` and `refl_data` default to bands first.
  Use `load_cube("samson_data.npz", key="cube", band_axis=-1)` for SAMSON.
  Object arrays such as its separate ground truth are never unpickled.
- Direct `HyperspectralCube(data)` construction expects bands last.
  Treat the underlying array as read-only because it can share input memory.
- True entries in `bad_band_mask` and `invalid_pixel_mask` exclude bands and
  pixels. Nonfinite values in retained bands invalidate the entire pixel.
  The original data remains intact. The spectra method returns a dense copy
  and the corresponding zero-based row and column indices.
- Toolkit NPZ files preserve values, masks, wavelength information and
  JSON-compatible metadata and georeference dictionaries. Save to a new
  path to avoid replacing an existing file.

## Development with uv

Use Python 3.11 or newer. From the repository root run

```sh
uv sync --locked --no-editable --reinstall-package hsi-toolkit
uv run --no-sync ty check
uv run --no-sync python -I -m unittest discover -s tests -v
uv build --wheel
```

Repeat the sync after source edits to refresh the installed package.
The installation tests expect a regular wheel installation. NumPy is the
only runtime dependency. The development group supplies ty.

Use the public types in `hsi_toolkit.types` for cube inputs, masks, wavelength
grids and spectra. Array dimensions and physical units are checked at runtime.
The package ships a `py.typed` marker. Static examples in `tests/type_contracts.py`
verify both accepted calls and diagnostic codes for invalid inputs.

## Research archive

The local branch `legacy` preserves internship code and evaluation scripts.
Use `git show legacy:docs/evaluation.md` for the original experiments.
Ignored datasets remain in the original checkout. See [license terms](LICENSE.md).
