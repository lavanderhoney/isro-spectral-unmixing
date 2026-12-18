# How much of a lunar spectrum do we need?

Experiments with Chandrayaan-2 Imaging Infrared Spectrometer (IIRS) data from my summer research internship at Nirma University's CSE Department, part of an ISRO-funded project. The manuscripts are unpublished. The benchmarks below are a later re-evaluation.

**Start here** · On a denoised IIRS strip, eight principal components represented 109 bands with a median reconstruction angle of 0.011° on held-out rows. This gives the neural models a concrete baseline to beat. The mineral predictions remain exploratory.

## Reproduce the baseline

From the repository root with Python 3.12 and Git LFS installed, run the following in a virtual environment.

```sh
git lfs pull
python -m pip install numpy==2.0.2
python scripts/benchmark_pca.py
```

The script reads the tracked 2019-12-08 08:14 strip (109 bands × 1,001 rows × 250 columns). It fits a mean and PCA basis on the first 800 rows and reconstructs the remaining 50,250 spectra. Every pixel keeps its spatial position.

| Components | Size ratio | Reflectance RMSE | Median angle | 95th percentile angle |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 27.18× | 0.000153 | 0.065° | 0.145° |
| 8 | 13.59× | 0.000023 | 0.011° | 0.023° |
| 16 | 6.80× | 0.000004 | 0.002° | 0.003° |

Size ratio divides the original float64 array bytes by the combined bytes of the scores, basis and mean. It excludes file encoding, metadata and wavelength grids. No downlink rate was measured. The split applies after preprocessing, so nearby pixels may be correlated. Small whole-spectrum errors can still hide changes to narrow absorption features.

## Two internship experiments

- **Spectral representation.** I contributed sections II.B, II.C, III and IV of the dimensionality reduction draft. The [constrained autoencoder experiments](src/mineral_analysis/unmixing/) use a nonlinear encoder and a linear mixing decoder. Nonnegative weights that sum to one make a mixture interpretation possible. Identifying the components requires independent evidence. [VAE experiments](src/dimension_reduction/) explore alternative representations.
- **Mineral candidates.** I proposed applying a classifier trained on labeled RELAB spectra to unlabeled IIRS observations. The [FFT pipeline](src/mineral_analysis/fft_classification_pipeline.py) clusters spectra by Fourier magnitudes and classifies each cluster's mean spectrum with a 1D CNN. A cluster mean may contain multiple minerals. The classifier has four choices and no unknown class.

See the [cross-scene measurements and validation issues](docs/evaluation.md). The original training scripts contain environment-specific paths and require additional data. The PCA command above is self-contained once Git LFS has fetched the sample.

## Data and attribution

We acknowledge data from [ISRO's Chandrayaan-2 mission](https://www.isro.gov.in/Chandrayaan2.html), archived at the Indian Space Science Data Centre (ISSDC). Laboratory spectra came from RELAB. See [repository terms](LICENSE.md).
