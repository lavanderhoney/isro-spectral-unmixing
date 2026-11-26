# Model Results & Visualizations (Chandrayaan-2 IIRS)

This directory contains experimental results, visualizations, and comparative evaluations from running spectral unmixing, dimensionality reduction, and clustering models on lunar hyperspectral data acquired by Chandrayaan-2's Imaging Infrared Spectrometer (IIRS).

---

## 📁 Directory Structure

```text
results/
├── abundance_maps/               # Spatial mineral / endmember abundance distributions
│   ├── ae/                       # Autoencoder (AE) abundance maps
│   ├── vae/                      # Variational Autoencoder (VAE) abundance maps
│   └── vca/                      # Vertex Component Analysis (VCA) abundance maps
│
├── reconstructions/              # Spectral reconstruction comparisons (Original vs. Reconstructed)
│   ├── ae/                       # Autoencoder spectral reconstructions
│   └── vae/                      # VAE spectral reconstructions
│
├── clustering/                   # Spatial mineral clustering (K-Means)
│   ├── original_spectra/         # K-Means performed directly on raw/original spectral bands
│   └── latent_space/             # K-Means performed on low-dimensional latent space
│       ├── ae/                   # Clustering in Autoencoder latent space
│       └── vae/                  # Clustering in VAE latent space
│
├── endmembers/                   # Extracted and learned endmember spectral profiles
│   ├── learnt_ems.png            # Endmembers learned via neural network decoder weights
│   └── vca_6ems_ch2_iir_nci_20210620T.png # 6 endmembers extracted using classical VCA
│
└── training/                     # Model convergence and training performance
    └── loss_curves.png           # Optimization loss curves
```

---

## 🔬 Description of Sub-Folders

### 1. `abundance_maps/`
Contains the spatial distribution maps representing fractional abundances for each extracted endmember (mineral component) across Chandrayaan-2 IIRS scene strips.
- **`ae/`**: Abundance maps produced from the bottleneck layers of unmixing Autoencoder models (including FCLS constrained versions).
- **`vae/`**: Abundance maps estimated via Variational Autoencoders.
- **`vca/`**: Abundance maps estimated using classical Vertex Component Analysis as a baseline.

### 2. `reconstructions/`
Contains pixel-level and band-level spectral plots comparing input spectra against reconstructed spectra.
- **`ae/`**: Evaluates how well deterministic autoencoders preserve key spectral absorption features.
- **`vae/`**: Evaluates reconstruction fidelity of probabilistic VAE models across calibrated and georeferenced scenes.

### 3. `clustering/`
Demonstrates mineral segmentation and spatial zone mapping using K-Means clustering.
- **`original_spectra/`**: Baseline clustering applied directly to high-dimensional raw spectral data.
- **`latent_space/`**: Clustering applied to the compressed representation:
  - **`ae/`**: Latent features from Autoencoders.
  - **`vae/`**: Latent features from Variational Autoencoders.

### 4. `endmembers/`
Spectral reflectance curves representing the pure constituent endmembers identified on the lunar surface.
- Compares data-driven endmembers learned by deep networks against geometric vertices extracted by classical VCA.

### 5. `training/`
Loss curves tracking model training metrics, convergence, reconstruction loss, and regularization penalties over epochs.

---

## 🛰️ Chandrayaan-2 IIRS Scene Identifiers
Filenames indicate the specific IIRS observation strips and timestamps processed, such as:
- `ch2_iir_nci_20210620T2110364457` / `20214457` (Observation strip from 2021-06-20)
- `ch20193802` (Observation strip from 2019)
- `ch202149094` (Observation strip from 2021)
- `ch2021georef` (Georeferenced 2021 observation data)

