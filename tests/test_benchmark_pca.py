import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.benchmark_pca import fit, pixels, read_cube


class TestPCA(unittest.TestCase):
    def test_pixel_order(self):
        cube = np.arange(24).reshape(2, 3, 4)
        np.testing.assert_array_equal(pixels(cube)[6], cube[:, 1, 2])

    def test_rank_one_generalizes_to_unseen_amplitudes(self):
        x = np.arange(1, 11)[:, None] * np.array([1, 3, 2]) + [3, 2, 1]
        mean, vectors = fit(x[:8])
        np.testing.assert_allclose(mean, x[:8].mean(axis=0))
        basis = vectors[:, :1]
        reconstructed = (x[8:] - mean) @ basis @ basis.T + mean
        np.testing.assert_allclose(reconstructed, x[8:])

    def test_reject_bad_grid_or_invalid_values(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scene.npz"
            for bands, value in [(3, 1.0), (2, np.nan)]:
                np.savez(path, den_refl_data=np.full((2, 3, 4), value),
                         wavelengths=np.arange(bands))
                with self.assertRaises(ValueError):
                    read_cube(path)


if __name__ == "__main__":
    unittest.main()
