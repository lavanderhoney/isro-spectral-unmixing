"""Measure spectral PCA reconstruction on spatially held-out IIRS pixels."""
import argparse
from pathlib import Path

import numpy as np


DEFAULT = Path(__file__).resolve().parents[1] / "data" / (
    "den_reflectance_ch2_iir_nci_20191208T0814159609_d_img_d18.npz"
)


def read_cube(path):
    with np.load(path) as data:
        cube = data["den_refl_data"].astype(np.float64, copy=False)
        wavelengths = data["wavelengths"]
    if cube.ndim != 3 or wavelengths.shape != (cube.shape[0],):
        raise ValueError(f"Expected (bands, rows, columns) and a wavelength per band in {path}")
    if not np.isfinite(cube).all():
        raise ValueError(f"Non-finite reflectance in {path}")
    return cube, wavelengths


def pixels(cube):
    return cube.reshape(len(cube), -1).T


def fit(x):
    mean = x.mean(axis=0)
    centered = x - mean
    _, vectors = np.linalg.eigh(centered.T @ centered)
    return mean, vectors[:, ::-1]


def evaluate(cube, mean, vectors, ranks=(4, 8, 16, 32)):
    x = pixels(cube)
    norms = np.linalg.norm(x, axis=1)
    print(f"{len(x)} pixels | rank | size ratio | RMSE | median angle | p95 angle (deg)")
    for rank in ranks:
        if rank > len(mean):
            raise ValueError("Rank exceeds the number of bands")
        basis = vectors[:, :rank]
        scores = (x - mean) @ basis
        reconstructed = scores @ basis.T + mean
        size = scores.nbytes + basis.nbytes + mean.nbytes
        denominator = norms * np.linalg.norm(reconstructed, axis=1)
        if np.any(denominator == 0):
            raise ValueError("Spectral angle undefined for zero-length spectra")
        cosine = np.einsum("ij,ij->i", x, reconstructed) / denominator
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        median, tail = np.percentile(angles, [50, 95])
        rmse = np.sqrt(np.mean((x - reconstructed) ** 2))
        print(f"{rank:20d} {x.nbytes / size:10.2f}x {rmse:.6f} {median:12.3f} {tail:10.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("extra", nargs="*", type=Path, help="Additional test scenes")
    args = parser.parse_args()
    cube, wavelengths = read_cube(args.source)
    split = cube.shape[1] * 4 // 5
    mean, vectors = fit(pixels(cube[:, :split]))
    print(args.source.name, f"fit rows [0, {split}), test remaining rows")
    evaluate(cube[:, split:], mean, vectors)
    del cube
    for path in args.extra:
        test, grid = read_cube(path)
        if not np.array_equal(grid, wavelengths):
            raise ValueError(f"Wavelength grid differs in {path}")
        print(path.name, "all rows")
        evaluate(test, mean, vectors)


if __name__ == "__main__":
    main()
