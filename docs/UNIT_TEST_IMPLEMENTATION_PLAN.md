# Exhaustive Unit Testing Implementation Plan — `isro-spectral-unmixing`

**Branch:** `test/unit-test-plan`  
**Target Environment (verified):** Python 3.12.0, `pytest 8.3.4`, `pytest-xdist 3.6.1`, `torch 2.5.1`, `numpy 2.0.2`, `scipy 1.13.1`, `scikit-learn 1.6.1`

---

## 1. Objectives & Scope

This plan defines an end-to-end, best-practice testing architecture for `isro-spectral-unmixing` so that every **data-preparation step**, **loss function**, **neural architecture**, **classical unmixing/clustering helper**, and **training/inference utility** can be verified deterministically in seconds—without running a full multi-epoch training loop on Chandrayaan-2 IIRS cubes.

Specifically, this suite is designed to:
1. **Catch silent ML bugs immediately** (shape mismatches, axis-permutation/reshaping corruption, train-test data leakage, `NaN`/`Inf` gradients, broken relative imports).
2. **Validate domain & mathematical invariants** (Abundance Non-negativity Constraint [ANC], Abundance Sum-to-One Constraint [ASC], Spectral Angle Distance [SAD] scale invariance, Spectral Information Divergence [SID] symmetry, KL/homology bounds).
3. **Enable fast, trustworthy Before/After verification of bug fixes** via deterministic single-batch overfit checks and a controlled multi-seed A/B evaluation harness.

---

## 2. Testing Best Practices & Engineering Standards

All tests implemented under this plan MUST adhere to the following standards:

1. **Test Pyramid & Explicit Markers**
   - `@pytest.mark.unit`: Fast (<100 ms/test), CPU-only, synthetic tensors/arrays, zero disk/network/real-data dependencies.
   - `@pytest.mark.integration`: Multi-component round-trips (e.g., synthetic `.npz` → dataloader → model train step → checkpoint save → `load_model_state_dict` → inference, and single-batch overfit convergence).
   - `@pytest.mark.slow`: Optional multi-seed convergence or larger-cube checks (excluded from fast PR runs via `-m "not slow"`).
2. **Hermetic & Environment-Independent Execution**
   - Never rely on hardcoded paths like `/teamspace/studios/this_studio/...` or `/kaggle/input/...`, or on Git-LFS files in `data/`.
   - Use `pytest`'s `tmp_path` for temporary `.npz`, `.npy`, `.pth`, `.oat`, `.xml`, `.csv`, and `.xls` fixtures.
   - Use `monkeypatch` to isolate environment paths and suppress interactive GUI calls (`matplotlib.pyplot.show`, `matplotlib.use("Agg")`).
3. **Strict Determinism**
   - An `autouse` fixture in `tests/conftest.py` seeds `random`, `numpy`, and `torch` before every test (`seed=42`) so failures are 100% reproducible.
4. **Synthetic Ground-Truth Linear Mixing Model (LMM) Fixtures**
   - Instead of testing with meaningless random noise alone, generate synthetic hyperspectral cubes from known endmembers $E \in \mathbb{R}^{M \times B}$ and ground-truth abundances $A \in \mathbb{R}^{(H \cdot W) \times M}$ (with $\sum_m A_{im} = 1, A_{im} \ge 0$) via $X = A E + \varepsilon$. This allows exact assertion of reconstruction, unmixing, and endmember-recovery behavior.
5. **Numerical & Gradient Sanity**
   - Every loss and model test verifies: finite outputs (`torch.isfinite`), expected analytical edge-case values (e.g., zero loss on identical inputs), non-`NaN` finite gradients after `.backward()`, and frozen-parameter invariance (e.g., `decoder.E.requires_grad is False`).
6. **Optional Dependency Guards**
   - Tests touching optional or platform-sensitive packages (`faiss`, `osgeo.gdal`, `ramanspy`, `pysptools`) must use `pytest.importorskip(...)` or clean mocks when testing pure logic, so core `unit` tests never crash due to an uninstalled binary wheel.

---

## 3. Phase 0: Testability & Import-Hygiene Prerequisites

Code inspection revealed several **import-time blockers** and **configuration gaps** that prevent `pytest` from cleanly importing modules under `src/`. These must be resolved first (in a small prerequisite commit/PR) before unit tests can import the code under test.

### 3.1 Packaging & Pytest Configuration (`pyproject.toml`)
- **Gap:** `pyproject.toml` currently declares `packages = ["mineral_analysis", "dimension_reduction"]` (omitting `utils`) and has no `[tool.pytest.ini_options]` or test dependencies.
- **Action:**
  - Add `"utils"` to `packages` under `[tool.setuptools]`.
  - Add `[project.optional-dependencies]`:
    ```toml
    test = ["pytest>=8.0", "pytest-cov>=5.0", "pytest-xdist>=3.5"]
    ```
  - Add `[tool.pytest.ini_options]`:
    ```toml
    [tool.pytest.ini_options]
    testpaths = ["tests"]
    pythonpath = ["src"]
    addopts = "-ra --strict-markers"
    markers = [
        "unit: fast isolated unit tests on synthetic data",
        "integration: multi-module pipeline and convergence tests",
        "slow: longer-running multi-seed or larger-cube tests",
    ]
    ```

### 3.2 Broken / Mismatched Imports Across `src/`
| File | Current Broken Import | Fix Required |
|---|---|---|
| `src/dimension_reduction/ss_vae/spatial_spectral_vae.py` | `from .utils import ...`<br>`from .loss import ...` | `from .ss_vae_utils import extract_sequential_data, extract_spectral_data`<br>`from .ssvae_loss import homology_loss, kl_loss, reconstruction_loss` |
| `src/dimension_reduction/ss_vae/optuna_hpo.py` | `from dimension_reduction.ss_vae.dataloaders import ...`<br>`from dimension_reduction.ss_vae.utils import ...` | `from utils.dataloaders import get_dataloaders_ssvae`<br>`from dimension_reduction.ss_vae.ss_vae_utils import extract_spectral_data` |
| `src/utils/dataloaders.py` | `from src.dimension_reduction.ss_vae.config import get_config` | `from dimension_reduction.ss_vae.config import get_config` (consistent with `package-dir = {"" = "src"}`) |
| `src/utils/inference_utils.py` | `from dimension_reduction.ss_vae.dataloaders import ...` | `from utils.dataloaders import get_dataloaders, get_dataloaders_ssvae, samson_dataloader, open_datacube` |
| `src/mineral_analysis/unmixing/train_ae.py` | `from dimension_reduction.ss_vae.metrics_logger import ...`<br>`from dimension_reduction.ss_vae.visualization import ...`<br>`from dimension_reduction.ss_vae.dataloaders import ...` | `from utils.metrics_logger import MetricsLogger`<br>`from utils.visualization import plot_losses`<br>`from utils.dataloaders import get_dataloaders, open_datacube` |

### 3.3 Top-Level Import Side Effects
Several files execute I/O, dataset scans, or training setup at module import time—causing immediate crashes in any environment without `/kaggle/input/...` or `/teamspace/studios/...`:
- `src/utils/raw_data_process.py`: Executes `data_dir.rglob("*.qub")` at top level (lines 18–31) and imports `osgeo.gdal` unconditionally; also calls undefined `plot_denoised(...)` on line 164. Move directory scanning into `main()` / `discover_files(data_dir)` and guard under `if __name__ == "__main__":`.
- `src/mineral_analysis/classification/relab_data_utils.py`: Scans `/teamspace/studios/.../data/RELAB data` at module level (lines 44–90) and crashes with `ValueError: max() arg is an empty sequence` when empty. Wrap dataset assembly in `build_relab_iirs_dataset(relab_dir, validity_xls_path)` and guard script execution under `if __name__ == "__main__":`.
- `src/mineral_analysis/classification/classification_models.py`: Calls `get_relab_iirs_data()` and builds `DataLoader`s at module level (lines 136–186). Move dataset loading/splitting into a helper or `if __name__ == "__main__":` so `SpectralCNN`, `SpectralLSTM`, `SpectralGRU`, `SpectrumDataset`, `augment_spectrum`, `oversample_and_augment`, `masked_cross_entropy_loss`, and `load_model_and_predict` can be imported cleanly.
- `src/mineral_analysis/unmixing/analyse_ae.py`: Runs `extract_latent_vectors`, `get_recon_spectra`, and `plt.show()` at top level. Wrap under `if __name__ == "__main__":`.
- `src/dimension_reduction/ss_vae/config.py`: `get_config()` calls `parser.parse_args()` when `sys.argv[0]` does not contain `ipykernel`/`spyder`. Under `pytest`, `sys.argv` contains pytest flags (e.g., `-k`, `-m`), causing `SystemExit: 2`. Update `get_config(argv=None)` to accept an optional argument list (defaulting to `[]` if `"pytest" in sys.modules` or `argv=[]` passed explicitly).

---

## 4. Target Test Directory Layout & Shared Fixtures

```text
tests/
├── conftest.py
├── unit/
│   ├── utils/
│   │   ├── test_dataloaders.py
│   │   ├── test_raw_data_process.py
│   │   ├── test_metrics_logger.py
│   │   ├── test_inference_utils.py
│   │   └── test_visualization.py
│   ├── dimension_reduction/
│   │   ├── ss_vae/
│   │   │   ├── test_config.py
│   │   │   ├── test_ss_vae_utils.py
│   │   │   ├── test_ssvae_loss.py
│   │   │   ├── test_local_sensing.py
│   │   │   ├── test_sequential_sensing.py
│   │   │   ├── test_spectral_encoder.py
│   │   │   └── test_spatial_spectral_vae.py
│   │   └── vae/
│   │       └── test_vae.py
│   └── mineral_analysis/
│       ├── test_endmember_extraction.py
│       ├── unmixing/
│       │   ├── test_ae.py
│       │   ├── test_ae2.py
│       │   ├── test_unmixing_losses.py
│       │   └── test_fft.py
│       ├── classification/
│       │   ├── test_relab_data_utils.py
│       │   └── test_classification_models.py
│       └── clustering/
│           └── test_clustering_funcs.py
└── integration/
    ├── test_ssvae_overfit_and_roundtrip.py
    ├── test_ae_vae_overfit_and_roundtrip.py
    └── test_ab_regression_harness.py
```

### Shared Fixtures (`tests/conftest.py`)
1. `seed_everything` (`autouse=True`): Sets `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`.
2. `disable_plotting` (`autouse=True`): Forces `matplotlib.use("Agg")` and monkeypatches `plt.show` to a no-op so no test ever blocks on a GUI window.
3. `synthetic_lmm_data`: Returns `(cube_bhw, cube_hwb, endmembers, abundances, wavelengths)` with small dimensions (e.g., `B=109`, `H=12`, `W=12`, `M=4`) where `endmembers` are distinct, strictly positive spectra (`(4, 109)`), `abundances` satisfy ANC & ASC (`(144, 4)`), and `cube_bhw` is exact `A @ E` reshaped to `(109, 12, 12)`.
4. `synthetic_datacube_npz(tmp_path, synthetic_lmm_data)`: Saves `den_refl_data` and `wavelengths` to `tmp_path / "synthetic_cube.npz"` and returns the path.
5. `synthetic_samson_npz(tmp_path)`: Saves a `(10, 10, 156)` `'cube'` array to `tmp_path / "samson.npz"` for `samson_dataloader` and `AE2` tests.

---

## 5. Detailed Test Specifications by Phase

### Phase 1: Data Preparation & Preprocessing (Highest Priority)

#### 1.1 `tests/unit/utils/test_dataloaders.py` (`src/utils/dataloaders.py`)
- **`open_datacube`**:
  - Valid `.npz` with `'den_refl_data'` (`109 x H x W` and `85 x H x W`) and `'wavelengths'` returns expected shapes.
  - Missing file raises `FileNotFoundError`.
  - `.npz` missing `'den_refl_data'` raises `KeyError`.
  - Invalid `ndim` (2D or 4D) or invalid band count (e.g., `B=50`) raises `ValueError`.
- **`extract_patches`**:
  - Output shape on `(B=10, H=12, W=14)` with `s=5` equals `(N=(12-5+1)*(14-5+1)=80, 10, 5, 5)`.
  - **Spatial-spectral alignment invariant (Bug Catcher):** Construct a cube where pixel `(r, c, b)` has unique deterministic value `1000*b + 100*r + c`. Verify patch `i` at `(r, c)` has exact `s x s` window `cube[:, r:r+s, c:c+s]` and does **not** scramble pixels across patches/channels. *(Note: current line 79 `patches.permute(0, 1).reshape(N, B, s, s)` is a prime candidate bug—`F.unfold` returns `(B*s*s, N)` so `permute(1, 0)` is required before `reshape(N, B, s, s)`!)*
- **`split_norm_patches`**:
  - Respects `test_size` parameter (e.g., `test_size=0.2` produces 80/20 split; `test_size=0.0` returns unsplit train/test). *(Will catch hardcoded `test_size=0.1` on line 91.)*
  - `scaling='none'` preserves exact values.
  - `scaling='standard'` produces ~0 mean and ~1 std on `patches_train`, and normalizes `patches_test` using **training** mean/std (no test-set leakage).
  - `scaling='minmax'` scales `patches_train` to `[0, 1]` and scales `patches_test` using **pre-normalized training** min/max without `UnboundLocalError`. *(Will catch lines 94–95 in-place overwrite & line 106 unbound `patches_train_n`/`patches_test_n`!)*
- **`SSVAEDataset`**:
  - `__len__` returns `N`.
  - `__getitem__(idx)` permutes `(B, s, s)` → `(s, s, B)` and preserves center pixel values.
- **`get_dataloaders_ssvae` & `get_dataloaders`**:
  - Yields batches of `(batch_size, s, s, B)` and `(batch_size, B)` respectively.
  - `test_size=0.0` returns full dataset for inference without dropping samples.
- **`samson_dataloader`**:
  - Verify pixel spectra integrity: each row in `X_flat_train` corresponds to one pixel across all `B` bands rather than interleaved bands across pixels. *(Will catch line 29–30 `moveaxis(cube, 2, 0)` before `reshape(H*W, B)`!)*

#### 1.2 `tests/unit/dimension_reduction/ss_vae/test_ss_vae_utils.py` (`src/dimension_reduction/ss_vae/ss_vae_utils.py`)
- **`extract_sequential_data`**: Input `(batch=4, s=5, s=5, B=12)` → output `(4, 25, 12)`; verify row-major ordering matches `batch_data[b, r, c, :] == seq[b, r*s + c, :]`.
- **`extract_spectral_data`**: Input `(batch=4, s=5, s=5, B=12)` → output `(4, 12)`; verify exact equality with `batch_data[:, 2, 2, :]` (center pixel). Test odd `s` (`3, 5, 7`).

#### 1.3 `tests/unit/utils/test_raw_data_process.py` (`src/utils/raw_data_process.py`)
- **`read_oat_solar_zenith`**: Write synthetic fixed-width `.oat` lines (>=530 chars) to `tmp_path` with known float angles at columns `521:530`, plus a short/malformed header line. Verify parsed floats, skipped short lines, and `NaN` for malformed numeric field.
- **`read_oat_timestamps`**: Write synthetic `.oat` timestamp lines at columns `18:47` (`YYYY MM DD HH MM SS MS`). Verify exact UTC epoch timestamp list.
- **`rad_to_refl`**: Build minimal PDS4 XML (`pds:start_date_time`, `pds:stop_date_time`), synthetic `.oat`, mocked solar flux table, and known constant radiance cube; verify analytical reflectance formula $\rho = \frac{\pi \cdot L}{\cos(\theta_s) \cdot E_0}$.
- **`filter_validbands`**: Verify extraction of valid bands only (1-based `Band Number` → 0-based indexing) and truncation to `[:109]`.

#### 1.4 `tests/unit/mineral_analysis/classification/test_relab_data_utils.py` (`src/mineral_analysis/classification/relab_data_utils.py`)
- **`match_relab_iirs_bands`**: Use `tmp_path` CSV and mocked band-validity DataFrame. Verify nearest-wavelength matching within `±10 nm`, exclusion of bands outside tolerance, and matching lengths of all 4 returned arrays.

---

### Phase 2: Loss Functions & Numerical Stability

#### 2.1 `tests/unit/dimension_reduction/ss_vae/test_ssvae_loss.py` (`src/dimension_reduction/ss_vae/ssvae_loss.py`)
- **`reconstruction_loss`**:
  - Identical tensors → `0.0` for both `'mse'` and `'huber'`.
  - Known analytic MSE on `[0, 2]` vs `[0, 0]` → `2.0`.
  - Unsupported criterion (e.g., `'l1'`) raises `ValueError`.
- **`kl_loss`**:
  - Standard normal `revised_mean=0, log_var=0, free_bits=0.0` → exact `0.0`.
  - With `free_bits=0.2` and `ld=4` → exact `0.2 * 4 = 0.8`.
  - Positive `mean` or non-zero `log_var` → strictly positive; finite gradients wrt `revised_mean` and `log_var`.
- **`homology_loss`**:
  - Identical strictly positive `xls == xss` → `0.0`.
  - Symmetry: `homology_loss(a, b) == homology_loss(b, a)`.
  - Strictly non-negative for positive inputs in `(0, 1]`.
  - **Edge-case probe:** Test behavior when `xls` or `xss` contains `0.0` (currently `log(xls / xss)` yields `NaN` without epsilon clamping—document/guard expected behavior).

#### 2.2 `tests/unit/mineral_analysis/unmixing/test_unmixing_losses.py` (`ae.py` & `ae2.py`)
- **`ae.spectral_angle_distance_loss`**:
  - Identical spectra → `~0.0` (within numerical tolerance of clamp).
  - Orthogonal spectra (e.g., `[1, 0, 0]` and `[0, 1, 0]`) → `~pi/2`.
  - **Scale invariance:** `SAD(2.5 * x_hat, x) ≈ SAD(x_hat, x)`.
  - **Stability probe:** Collinear float32 vectors where dot product slightly exceeds `1.0`—verify no `NaN` in forward or backward! *(Note: line 101 `torch.clamp(cos_theta, -1.0 + 1e-4, 1.0 + 1e-4)` has upper bound `> 1.0`, which can still trigger `acos` NaNs; test will verify whether fix is needed.)*
- **`ae.spectral_information_divergence_loss`**:
  - Identical positive spectra → `0.0`.
  - Symmetry: `SID(a, b) == SID(b, a)`.
  - Non-negativity and scale invariance (`SID(3*a, b) ≈ SID(a, b)` for `a, b >> eps`).
  - Zero-vector stability: `x_hat = zeros` produces finite output (no `NaN`).
- **`ae.total_variation`**:
  - Identical endmember rows (`E` rank-1 constant rows) → `0.0`.
  - Distinct orthogonal endmembers → strictly positive; finite non-zero gradients when `E.requires_grad=True`.
- **`ae.entropy_loss`**:
  - Uniform abundance `z = [0.25, 0.25, 0.25, 0.25]` → `~ln(4)`.
  - One-hot abundance `z = [1, 0, 0, 0]` → `~0.0`.
- **`ae2` losses**:
  - Verify `ae2.spectral_angle_distance_loss` works for `input_dim != 156` or explicitly document/test the `156`-band assumption (line 103 hardcodes `.view(-1, 1, 156)`).

#### 2.3 `tests/unit/mineral_analysis/classification/test_classification_losses.py`
- **`masked_cross_entropy_loss`**:
  - All-ones mask matches standard `F.cross_entropy`.
  - Zero-mask sample contributes `0.0` weight to batch loss; half-masked sample has `0.5` weight.

---

### Phase 3: Model Architectures & Forward/Backward Contracts

#### 3.1 SS-VAE Submodules (`tests/unit/dimension_reduction/ss_vae/`)
- **`test_local_sensing.py` (`LocalSensingNet`)**:
  - `compute_kernel_sizes(s, num_layers)` reduces spatial size to `1x1` at final layer for `(s=5, L=3)`, `(s=7, L=3)`, `(s=7, L=4)`, `(s=9, L=3)`.
  - Forward shape `(batch=4, s, s, B) → (4, ld // 4)` and outputs in `[0, 1]` (Sigmoid).
- **`test_sequential_sensing.py` (`SequentialSensingNet`)**:
  - Forward shape `(batch=4, s*s, B) → (4, ld // 4)` and outputs in `[0, 1]`.
- **`test_spectral_encoder.py` (`SpectralEncoder`)**:
  - Forward shape `(batch=4, B) → (mean: (4, ld // 2), log_var: (4, ld))`.
  - Gradients flow through skip connections to `enc_linear1`.
- **`test_spatial_spectral_vae.py` (`SpatialSpectralEncoder`, `SpatialSpectralDecoder`, `SpatialSpectralNet`)**:
  - `SpatialSpectralNet(n_bands=20, patch_size=5, ld=4, hidden_dim=16, em_spectra=np.ones((4, 20)))`:
    - Input `(4, 5, 5, 20)` returns `(z: (4, 4), mean: (4, 4), recon: (4, 20))`.
    - `z >= 0` and `z.sum(dim=1)` equals `1.0` (when `constraint='softmax'`).
    - `model.encoder.kl_loss_term` and `model.encoder.homology_loss_term` are scalar finite tensors attached to autograd graph.
    - `model.decoder.E.requires_grad` is `False`; encoder parameters receive finite gradients after `loss.backward()`.
    - Non-negative `E_positive` in `decode(z)` even if `em_spectra` contains negative entries (ReLU applied to `self.E`).
    - `torch.no_grad()` / `eval()` execution compatibility.

#### 3.2 VAE & Unmixing Autoencoders
- **`tests/unit/dimension_reduction/vae/test_vae.py` (`VAE`)**:
  - `encode` shapes `(batch, latent_dim)` for `mean` & `log_var`.
  - `sample` obeys ANC & ASC (`z >= 0`, `z.sum(dim=1) ≈ 1`).
  - `decode` returns `(x_hat, E_positive)` with `E_positive >= 0` and `x_hat` linear combination of `E_positive`.
  - `forward` returns `(mean, log_var, out)` with finite gradients on combined SAD + SID + KL loss.
- **`tests/unit/mineral_analysis/unmixing/test_ae.py` (`AE`)**:
  - Both `constraint='softmax'` and `constraint='man'` satisfy `z >= 0` and `z.sum(dim=1) ≈ 1`.
  - Invalid constraint raises `ValueError`.
  - `E` remains frozen (`requires_grad=False`).
  - `decode` raises `RuntimeError` if `z` contains `NaN`/`Inf` (or assertion error).
- **`tests/unit/mineral_analysis/unmixing/test_ae2.py` (`AE2`, `ASC`)**:
  - Test `ASC` on `(batch=8, M=4)`: assert abundance sums equal `1.0` along `dim=1` (per-pixel sum-to-one). *(Note: `ae2.py` line 14 currently divides by `torch.sum(input, dim=0)`, summing across the batch instead of endmembers—this test will immediately catch it!)*
  - Test `AE2` forward shapes for `'softplus'`, `'softmax'`, `'man'`, and `ValueError` on invalid constraint.

#### 3.3 Mineral Classification Models (`tests/unit/mineral_analysis/classification/test_classification_models.py`)
- **`SpectralCNN`, `SpectralLSTM`, `SpectralGRU`**:
  - Verify forward output shapes `(batch=4, 4)` for `(batch=4, 1, 109)` input (`SpectralCNN` `fc1` expects `3456 = 128 * 27` which corresponds to `L=109`).
  - `SpectralLSTM` and `SpectralGRU` work with arbitrary sequence lengths `L` (e.g., `50, 109`).
- **`SpectrumDataset`, `augment_spectrum`, `oversample_and_augment`**:
  - `augment_spectrum` preserves shape and clips values strictly to `[0, 1]`.
  - `oversample_and_augment` balances all class counts to `max_count` and preserves shape.
- **`load_model_and_predict`**:
  - Round-trip using a saved `tmp_path` checkpoint: verifies class indices in `[0, 3]`, probabilities summing to `1.0`, and `ValueError` on non-2D `endmembers`.

---

### Phase 4: Utilities, Endmember Extraction & Downstream Analysis

#### 4.1 `tests/unit/utils/test_metrics_logger.py` (`MetricsLogger`)
- `reset_epoch()` zeros all accumulators and `count`.
- `update('train', total=1.0, recon=0.5, kl=0.2)` increments `count` and flips `regularization_losses[0] = True`.
- **Edge-case probe:** `update('train', total=1.0, recon=0.5, kl=0.0)`—verify whether `kl=0.0` is tracked (`if kl:` currently skips `0.0`, should be `if kl is not None:`).
- `finalize_epoch` computes exact arithmetic means across batches, appends to `history`, and `get_latest` returns most recent epoch values.
- `save_history(tmp_path / "hist.npy")` saves loadable dict.

#### 4.2 `tests/unit/dimension_reduction/ss_vae/test_config.py` (`get_config`)
- Verify default values (`patch_size=5`, `latent_dim=12`, `hidden_dim=64`, `beta=1`, `free_bits=0.1`).
- Verify CLI override parsing (e.g., `["--batch_size", "16", "--epochs", "5"]`).

#### 4.3 `tests/unit/utils/test_inference_utils.py` (`load_model_state_dict`)
- Save mock checkpoints for `'ss-vae'`, `'vae'`, `'ae'`, `'ae2'` both **with** and **without** `_orig_mod.` key prefixes (simulating `torch.compile`).
- Verify `load_model_state_dict` strips `_orig_mod.`, restores exact parameter weights, and puts models in eval / expected state.

#### 4.4 `tests/unit/mineral_analysis/test_endmember_extraction.py` (`endmember_extraction.py`)
- Unsupported `algorithm='invalid'` raises `ValueError`.
- `algorithm='vca'` with `wavelengths=None` raises `ValueError`.
- On synthetic noise-free LMM cube (`H_t: (16, 16, 20)`, `M=3` distinct endmembers with pure pixels present):
  - `extract_endmembers(..., algorithm='vca', n_endmembers=3, show_endmembers=False, show_amaps=False)` returns `(3, 20)` endmembers.
  - Same for `'nfindr'`, `'atgp'`, `'fippi'` (note: check return signature bug in lines 130/147/159/171 where `return em, amap if show_amaps else em` parses as `(em, (amap if show_amaps else em))`, raising `UnboundLocalError` when `show_amaps=False`!).

#### 4.5 `tests/unit/mineral_analysis/unmixing/test_fft.py` (`fft.py`)
- `spectral_fft_features`: `(8, 8, 30)` with `keep=16` → `(64, 16)`; `keep=100` clamps cleanly to `rfft` bin count `30//2 + 1 = 16`; non-3D input raises `ValueError`.
- DC-removal check: adding a constant offset `+5.0` to all bands of a pixel does not change its `spectral_fft_features`.
- `extract_endmembers_fft`: returns `(n_endmembers, B)` and `(H, W)` integer label map; identical outputs for fixed `random_state`.

#### 4.6 `tests/unit/mineral_analysis/clustering/test_clustering_funcs.py` (`clustering_funcs.py`)
- `gmm_clustering`: returns `(rows, cols)` label array with `<= n_clusters` unique labels.
- `kmeans_clustering` & `silhouette_coefficient` (guarded with `pytest.importorskip("faiss")`): returns `(rows, cols)` labels and silhouette score in `[-1.0, 1.0]` on well-separated synthetic Gaussian blobs (score > 0.5).

---

### Phase 5: Integration & Before/After Bug-Fix Verification Harness (`tests/integration/`)

#### 5.1 Single-Batch Overfit & End-to-End Round-Trip
- `test_ssvae_overfit_and_roundtrip.py`:
  1. Generate synthetic LMM `.npz` cube (`B=20, H=15, W=15, M=4`, `s=5`).
  2. Build `get_dataloaders_ssvae(..., batch_size=16, test_size=0.2)`.
  3. Extract VCA endmembers (`(4, 20)`).
  4. Initialize `SpatialSpectralNet(..., ld=4, ...)` and train on 1 batch for 40 Adam steps.
  5. **Assert:** Final loss < initial loss, SAD decreases, all parameters/gradients finite, `decoder.E` unchanged.
  6. Save checkpoint with `model_state` + `config`, reload via `load_model_state_dict('ss-vae', ...)`, run `torch.inference_mode()` forward pass, assert identical outputs to pre-save eval outputs.
- `test_ae_vae_overfit_and_roundtrip.py`:
  - Equivalent 1-batch overfit + checkpoint round-trip for `AE` and `VAE` on synthetic LMM `(N, 20)` spectra.

#### 5.2 Controlled Before/After Bug-Fix Benchmark Protocol (`test_ab_regression_harness.py` / `scripts/benchmark_eval.py`)
To answer *"Did my bug fix or data-prep change actually improve the model?"*, build a lightweight, deterministic benchmark runner (executable in ~10–30 seconds on CPU or <5s on GPU using a fixed cropped cube or synthetic LMM benchmark):
1. **Fixed Seed & Fixed Split:** Record `seed` (`42, 123, 999`), fixed train/test patch indices, and fixed VCA endmembers.
2. **Scale-Invariant Evaluation Metrics on Held-Out `test_dl`:**
   - Mean **SAD** (degrees/radians) between `recon` and `input_spectra` (invariant to scaling changes).
   - Mean **SID** between `recon` and `input_spectra`.
   - **RMSE** in unscaled reflectance space.
   - **Abundance Health:** Mean entropy of `z`, fraction of active endmembers (`z.mean(dim=0) > 0.01`), and `kl_loss` (to detect posterior collapse).
   - **Synthetic Ground-Truth Check (when using LMM fixture):** Abundance RMSE $\text{RMSE}(z, A_{\text{true}})$ after optimal permutation matching (`scipy.optimize.linear_sum_assignment`).
3. **JSON Baseline Diffing:** Save metrics to a JSON report (`baseline.json` on `main` vs `candidate.json` on fix branch) and compare deltas across seeds before declaring an improvement.

---

## 6. CI/CD, Coverage Targets & Execution Commands

### Local Developer Commands
```bash
# Fast unit tests only (target: < 5 seconds)
pytest -m unit

# All unit + integration tests in parallel
pytest -n auto -m "not slow"

# Full coverage report on src/
pytest --cov=src --cov-report=term-missing --cov-report=html
```

### Coverage Targets
| Module Group | Target Line Coverage | Notes |
|---|---|---|
| `src/dimension_reduction/ss_vae/ssvae_loss.py`, `ss_vae_utils.py`, `local_sensing.py`, `sequential_sensing.py`, `spectral_encoder.py`, `spatial_spectral_vae.py` | **>= 90%** | Core active research architecture |
| `src/utils/dataloaders.py`, `metrics_logger.py`, `inference_utils.py` | **>= 85%** | Critical data & checkpoint integrity |
| `src/mineral_analysis/unmixing/ae.py`, `ae2.py`, `fft.py`, `endmember_extraction.py` | **>= 85%** | Loss math & classical baselines |
| `src/dimension_reduction/vae/vae.py`, `classification/` | **>= 80%** | Guarded for optional file fixtures |

### GitHub Actions CI (`.github/workflows/tests.yml`)
- Trigger on `push` and `pull_request` to `main`.
- Matrix: Python `3.12`, OS `ubuntu-latest`.
- Install CPU-only PyTorch + `pip install -e ".[test]"` + core scientific deps (`numpy`, `scipy`, `scikit-learn`, `pandas`, `openpyxl`, `xlrd`).
- Run `pytest -m "unit or integration" --cov=src --cov-report=xml`.

---

## 7. Phased Execution Roadmap

1. **PR 1 — Phase 0 (Prerequisites):** Fix `pyproject.toml`, broken imports in `ss_vae` / `utils` / `train_ae.py`, `get_config` pytest compatibility, and guard top-level script code under `if __name__ == "__main__":`.
2. **PR 2 — Phase 1 & 2 (Data Prep + Losses + `conftest.py`):** Implement `tests/conftest.py` LMM fixtures + all Phase 1 data-prep tests + Phase 2 loss tests. *(Note: tests that expose existing bugs in `extract_patches`, `split_norm_patches`, `samson_dataloader`, `AE2.ASC`, or `extract_endmembers` should be fixed alongside their corresponding bug-fix commits or marked `@pytest.mark.xfail(strict=True, reason="...")` until fixed.)*
3. **PR 3 — Phase 3 (Models):** Implement all model forward/backward/invariant unit tests (`SS-VAE`, `VAE`, `AE`, `AE2`, `SpectralCNN/LSTM/GRU`).
4. **PR 4 — Phase 4 & 5 (Utils, Analysis, Integration & CI):** Implement `MetricsLogger`, `inference_utils`, `endmember_extraction`, `fft`, `clustering_funcs`, integration round-trips, the A/B benchmark harness, and `.github/workflows/tests.yml`.
