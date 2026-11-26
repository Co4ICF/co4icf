# Co4ICF

Official implementation of Co4ICF, a framework for pulse generation, surrogate modeling, and optimization in inertial confinement fusion (ICF).

**Co4ICF: Co-evolving Physics-Informed Surrogate and RL-based Pulse Optimizer for Inertial Confinement Fusion**

Jiatong Zhao, Tengyue Zhang, Yuhan Wang, Fuyuan Wu, and Junchi Yan

[ACM Digital Library](https://doi.org/10.1145/3770855.3818998) · [arXiv](https://arxiv.org/abs/2607.10366) · [Paper PDF](https://arxiv.org/pdf/2607.10366)

## News

- 🎉 Our paper was accepted at **KDD 2026** and is now available in the [conference proceedings](https://doi.org/10.1145/3770855.3818998).

## Overview

```
src/
├── co4icf/
│   ├── pipeline/               # pulse data generation pipeline
│   │   ├── benchmark/              # data processing & generation scripts
│   │   │   ├── gen_fourier.py          # Fourier-domain noise pulse generation
│   │   │   ├── gen_pca_noise.py        # PCA decomposition + noise pulse generation
│   │   │   ├── proc_h5_to_parquet.py   # H5 -> Parquet conversion
│   │   │   ├── proc_merge_h5.py        # Merge multiple H5 files
│   │   │   ├── proc_scale_lpower.py    # Scale LPOWER in H5 files
│   │   │   └── _common.py              # shared utilities
│   │   ├── ingest/                 # raw data processing script
│   │   │   ├── raw2real.py
│   │   │   └── raw2real.yaml
│   │   ├── simu/                   # MULTI-IFE simulation pipeline (submodule)
│   │   └── schema.py               # H5 data schema definition
│   ├── vae/
│   │   ├── model/                  # VAE variants
│   │   │   ├── vae.py                  # vanilla VAE
│   │   │   ├── convvae.py              # convolutional VAE
│   │   │   ├── swae.py                 # Sliced Wasserstein AE
│   │   │   ├── convswae.py             # convolutional SWAE
│   │   │   └── tcvae.py                # TC-VAE (β-VAE with total correlation)
│   │   ├── dataset/                # H5Dataset
│   │   ├── train.py                # training entry point
│   │   ├── trainer.py              # Trainer class
│   │   ├── infer.py                # inference
│   │   ├── eval.py                 # evaluation
│   │   ├── sample.py               # latent sampling
│   │   ├── analyze.py              # latent space analysis
│   │   ├── losses.py               # VAE loss functions
│   │   └── utils.py
│   ├── surrogate/
│   │   ├── model/                  # surrogate architectures
│   │   │   ├── mlp.py                  # MLP surrogate
│   │   │   └── modules.py             # shared building blocks
│   │   ├── dataset/                # H5Dataset
│   │   ├── train_nar.py            # NAR training entry point
│   │   ├── trainer_mlp.py          # MLP trainer
│   │   ├── losses.py               # physics-informed + standard losses
│   │   └── utils.py
│   └── evolve/                     # co-evolving optimization framework
│       ├── env.py                  # RL environment (surrogate-based)
│       ├── train_ppo.py            # PPO training
│       ├── run_bo.py               # Bayesian optimization baseline
│       ├── calibration.py          # surrogate calibration
│       └── callbacks.py            # training callbacks
```

Co4ICF mainly contains the following components:

- **Co4ICF pipeline**: a data processing pipeline for ICF simulation data generation, preprocessing and filtering.
    - *Pulse generation*: provides various synthetic pulse parameters for ICF simulation.
        - VAE (`co4icf/vae`)
        - Fourier-domain noise
        - PCA Sampling
    - *Data processing*: convert the simulation data to a unified HDF5/Parquet database (schema v2).
- **Co4ICF vae**: a variational autoencoder model for pulse generation.
- **Co4ICF surrogate**: a physics-informed surrogate model that incorporates both standard loss and physics-based loss terms for improved accuracy and generalization.
- **Co4ICF evolve**: a co-evolving framework that advances ICF modeling and design in a progressive manner.


## Environment Setup

This project uses a **two-tool** dependency strategy: `conda` for Fortran compiler and runtime, `uv` for Python interpreter and packages.

0. Install conda and uv:

    - **conda** (Miniforge recommended if not already installed):

        ```bash
        curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh | bash
        ```

    - **uv**:

        ```bash
        curl -LsSf https://astral.sh/uv/install.sh | sh
        ```

1. Fortran toolchain via conda:

    ```bash
    conda env create -n icf-fortran -f environment.yml
    conda activate icf-fortran
    ```
    > If you are not running Fortran simulations, you can skip conda entirely.
2. Python dependencies via uv: Run the following in the same shell where the conda environment is active (so `gfortran` is on `PATH`):
    ```bash
    # Install all runtime dependencies (includes torch CUDA 12.4 wheel)
    uv sync

    # Also install dev dependencies (ruff / mypy / pytest)
    uv sync --extra dev
    ```
    `uv` downloads and manages Python 3.11 automatically — no need to install Python inside conda.

    > **PyTorch / CUDA**: `torch` is pulled from `https://download.pytorch.org/whl/cu124` (CUDA 12.4).
    > This is already configured in `[tool.uv.sources]` inside `pyproject.toml`; no extra flags needed.

### Daily usage

```bash
# Activate the Fortran toolchain (only needed for simulation or Fortran compilation)
conda activate icf-fortran

# Run any command inside the uv-managed environment
uv run python scripts/raw2real.py
uv run icf-run          # equivalent to: uv run python -m src.run

# Drop into an interactive shell with all dependencies available
uv run bash
```

<!-- ## Quick Start -->
