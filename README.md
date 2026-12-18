# HSI Toolkit

A Python toolkit for hyperspectral imagery, starting with Chandrayaan-2 IIRS.
This development build verifies packaging and isolated imports. Cube readers,
analysis and the interactive application are planned.

## Verify a wheel

Use Python 3.11 or newer in a fresh virtual environment. From the repository root run

```sh
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install --no-index --find-links dist hsi-toolkit
python -m pip check
python -I -m unittest discover -s tests -v
```

The package currently needs no runtime dependencies. The tests target a regular
wheel install and require no mission files, model weights or GPU.

## Research archive

The local branch `legacy` preserves the internship code and evaluation scripts.
Use `git show legacy:docs/evaluation.md` to inspect the historical experiments.
Ignored datasets remain in the original checkout. Keep them outside this package.
The processed IIRS demonstration and independent calibration work have separate
release criteria. See [license terms](LICENSE.md).
