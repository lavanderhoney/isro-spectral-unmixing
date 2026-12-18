"""Validated hyperspectral cubes in row, column, band order."""
from dataclasses import dataclass, field

import numpy as np


def _mask(value, shape, name):
    if value is None:
        return np.zeros(shape, dtype=bool)
    mask = np.asarray(value)
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError(f"{name} must be boolean with shape {shape}")
    return mask.copy()


@dataclass(eq=False)
class HyperspectralCube:
    """Data may share memory with the input. True mask entries are excluded."""

    data: np.ndarray
    wavelengths: np.ndarray | None = None
    wavelength_unit: str | None = None
    bad_band_mask: np.ndarray | None = None
    invalid_pixel_mask: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    georeference: dict | None = None

    def __post_init__(self):
        x = self.data = np.asarray(self.data)
        if x.ndim != 3 or not x.size or x.dtype.kind not in "iuf":
            raise ValueError("Expected a nonempty real numeric (rows, columns, bands) array")
        bands = x.shape[-1]
        self.bad_band_mask = _mask(self.bad_band_mask, (bands,), "bad_band_mask")
        self.invalid_pixel_mask = _mask(
            self.invalid_pixel_mask, x.shape[:2], "invalid_pixel_mask"
        )
        # Keep spatial coordinates even when a retained band has missing data.
        for i in np.flatnonzero(~self.bad_band_mask):
            self.invalid_pixel_mask |= ~np.isfinite(x[..., i])

        if self.wavelengths is not None:
            w = np.asarray(self.wavelengths)
            if w.shape != (bands,) or w.dtype.kind not in "iuf":
                raise ValueError(f"Expected {bands} numeric wavelengths in band order")
            w = w.astype(float)
            if not np.isfinite(w).all() or (w <= 0).any() or len(np.unique(w)) != bands:
                raise ValueError("Wavelengths must be finite, positive and distinct")
            self.wavelengths = w
        if self.wavelength_unit is not None:
            if self.wavelengths is None or self.wavelength_unit not in ("nm", "um", "µm"):
                raise ValueError("Supply wavelengths with unit nm, um or µm")
        if not isinstance(self.metadata, dict) or (
            self.georeference is not None and not isinstance(self.georeference, dict)
        ):
            raise ValueError("Metadata and georeference must be dictionaries")

    def wavelengths_nm(self):
        """Require a known physical grid only for wavelength-based operations."""
        if self.wavelengths is None or self.wavelength_unit is None:
            raise ValueError("Provide band wavelengths and their unit for physical selection")
        return self.wavelengths * (1 if self.wavelength_unit == "nm" else 1000)

    def spectra(self):
        """Return valid spectra and their (row, column) coordinates in row-major order."""
        if self.bad_band_mask.all() or self.invalid_pixel_mask.all():
            raise ValueError("No valid spectra or bands")
        coords = np.argwhere(~self.invalid_pixel_mask)
        values = self.data[~self.invalid_pixel_mask]
        if self.bad_band_mask.any():
            values = values[:, ~self.bad_band_mask]
        return values, coords
