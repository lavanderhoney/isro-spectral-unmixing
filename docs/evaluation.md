# What survives a change of scene?

## Eight-component PCA

The basis was fitted once on rows 0 through 799 of the first denoised strip. The remaining strips share the same 109 stored wavelengths. The reduction draft mentions 108 bands, so these results apply to the archived arrays only.

| IIRS observation | Pixels tested | Median angle | 95th percentile | Median value across four cluster spectra |
| --- | ---: | ---: | ---: | ---: |
| 20191208T0814159609, remaining rows | 50,250 | 0.011° | 0.023° | 0.0965 |
| 20191208T1407123802 | 250,000 | 0.062° | 0.108° | 0.1619 |
| 20210620T2110364457 | 250,000 | 0.733° | 1.019° | 202.63 |
| 20211214T2146149094 | 250,000 | 1.018° | 1.343° | 236.07 |

The final column uses the full strips, independently of the PCA split. The stored scales differ substantially. Check product identifiers, units, scale factors, offsets and preprocessing history before interpreting differences as geology. Centered PCA uses a training mean, so changing the input scale can affect even the reconstruction angle.

## Can the same spectral shape produce different mineral predictions?

Yes. For each strip, the existing FFT routine centered each spectrum, took the first 24 Fourier magnitudes, clustered with K-means (four groups, seed 42), then averaged the original spectra within each group. I kept these means fixed and varied only their gain before CNN inference.

| Observations | Stored values | Changed gain |
| --- | --- | --- |
| Two 2019 strips | 5 ilmenite, 3 pyroxene | ×1,000 gave 8 plagioclase |
| Two 2021 strips | 8 plagioclase | ×0.001 gave 8 pyroxene |

All plagioclase scores above rounded to 100.00%. The gains are diagnostic perturbations only. Neither gain establishes correct units or labels. This test demonstrates a way to reproduce the saturated predictions without changing spectral shape. It cannot determine what minerals are present.

## Reproduction with local assets

Only the first strip is tracked. The CNN check also requires PyTorch, scikit-learn, Matplotlib and a local checkpoint. The tested SpectralCNN.pth has SHA-256 `24c893a978d90fdc513b0314e904c99626da67034adc3d608297023162ea5d9e`. The June 2021 file without the copy suffix failed ZIP validation, so the commands use the readable copy. Run in PowerShell from the repository root.

```powershell
$first = 'data/den_reflectance_ch2_iir_nci_20191208T0814159609_d_img_d18.npz'
$extra = @(
  'data/den_reflectance_ch2_iir_nci_20191208T1407123802_d_img_d18.npz'
  'data/den_reflectance_ch2_iir_nci_20210620T2110364457_d_img_hw1 (1).npz'
  'data/den_reflectance_ch2_iir_nci_20211214T2146149094_d_img_hw1.npz'
)
python scripts/benchmark_pca.py @extra
python -m scripts.check_gain models/SpectralCNN.pth $first @extra
python -m unittest discover -s tests
```

## What would change the conclusions?

1. **Laboratory accuracy.** The [training script](../src/mineral_analysis/classification/classification_models.py) discards the initial random split. Its weighted sampler yields positions within the training weights but indexes the full dataset, allowing test rows into training. The augmented arrays also reuse the original masks. Split by specimen before augmentation, keep masks paired, sample within the training subset and check specimen IDs for overlap. Recompute per-class recall and a confusion matrix on untouched samples before citing any accuracy.
2. **Lunar inference.** Verify the physical units and wavelength alignment of every strip and laboratory sample. Compare the CNN with nearest-reference spectral angles and allow an unknown outcome. Independent reference observations are needed to evaluate lunar predictions.
3. **Representation quality.** Compare the constrained AE and PCA on the same strips at equal stored bytes, including decoder parameters. Measure error in absorption depths and band centers as well as full-spectrum angles. If PCA meets the application tolerance at lower cost, use it.
