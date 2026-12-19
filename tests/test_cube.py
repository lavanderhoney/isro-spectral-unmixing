import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal

from hsi_toolkit import HyperspectralCube, load_cube, save_cube


class CubeTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cube.npz"
        self.x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        self.grid = [500, 600, 700, 800]

    def test_axis_and_pixel_order(self) -> None:
        for axis in range(3):
            cube = load_cube(np.moveaxis(self.x, 2, axis), wavelengths=self.grid)
            assert_array_equal(cube.data, self.x)
            values, coords = cube.spectra()
            assert_array_equal(coords, list(np.ndindex(2, 3)))
            assert_array_equal(values, self.x.reshape(6, 4))

    def test_npy_requires_layout_without_grid(self) -> None:
        path = self.path.with_suffix(".npy")
        np.save(path, self.x)
        with self.assertRaisesRegex(ValueError, "band_axis"):
            load_cube(path)
        cube = load_cube(path, band_axis=-1)
        assert_array_equal(cube.data, self.x)
        with self.assertRaisesRegex(ValueError, "wavelengths"):
            cube.wavelengths_nm()

    def test_bad_grids(self) -> None:
        for grid in ([1, 2], [1, 2, 3, np.nan], [0, 1, 2, 3], [1, 2, 3, 3]):
            with self.assertRaises(ValueError):
                HyperspectralCube(self.x, grid)

    def test_invalid_arrays_and_masks(self) -> None:
        for x in (self.x[0], self.x[:0], self.x.astype(complex)):
            with self.assertRaises(ValueError):
                HyperspectralCube(x)
        with self.assertRaises(ValueError):
            HyperspectralCube(self.x, bad_band_mask=[1, 0, 0, 0])  # ty: ignore[invalid-argument-type]
        with self.assertRaises(ValueError):
            HyperspectralCube(self.x, invalid_pixel_mask=np.zeros((3, 2), bool))

    def test_roundtrip_preserves_masks_and_coordinates(self) -> None:
        self.x[0, 1, 1] = np.nan
        self.x[1, 2, 0] = np.inf
        cube = HyperspectralCube(
            self.x, [.5, .6, .7, .8], "um",
            bad_band_mask=[False, True, False, False],
            invalid_pixel_mask=[[True, False, False], [False, False, False]],
            metadata={"sensor": "test"}, georeference={"transform": [1, 2, 3]},
        )
        save_cube(cube, self.path)
        out = load_cube(self.path)
        assert_array_equal(out.data, self.x)
        assert_array_equal(out.wavelengths_nm(), self.grid)
        self.assertEqual(out.metadata, cube.metadata)
        self.assertEqual(out.georeference, cube.georeference)
        values, coords = out.spectra()
        assert_array_equal(coords, [[0, 1], [0, 2], [1, 0], [1, 1]])
        assert_array_equal(values, self.x.reshape(-1, 4)[1:5, [0, 2, 3]])

    def test_legacy_archives(self) -> None:
        np.savez(self.path, den_refl_data=self.x.transpose(2, 0, 1), wavelengths=self.grid)
        assert_array_equal(load_cube(self.path).data, self.x)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            load_cube(self.path, wavelengths=self.grid[::-1])
        np.savez(self.path, cube=self.x, gt={"private": True})
        assert_array_equal(load_cube(self.path, band_axis=-1).data, self.x)
        with self.assertRaises(ValueError):
            load_cube(self.path, key="gt", band_axis=0)

    def test_ambiguous_inputs(self) -> None:
        np.savez(self.path, data=self.x, cube=self.x)
        with self.assertRaisesRegex(ValueError, "key"):
            load_cube(self.path, band_axis=-1)
        with self.assertRaisesRegex(ValueError, "band_axis"):
            load_cube(np.ones((4, 4, 4)), wavelengths=self.grid)
