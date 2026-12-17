# Shared-bias physics-informed neural network with conformable gradient training for time-conformable differential equations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314209.svg)](https://doi.org/10.5281/zenodo.25314209)

This repository contains the Python source code for reproducing the numerical experiments reported in the following article:

**Hayman Thabet.** *Applied Soft Computing*, 206 (2027), 116902.  
https://doi.org/10.1016/j.asoc.2026.116902

The code covers forward problems, ablation studies, robustness and sensitivity analyses, inverse parameter identification, adaptive sampling, and the two-dimensional cylinder-wake benchmark.

## Main experiments

- Time-conformable Burgers equation
- Time-conformable Burgers–Fisher equation
- Time-conformable reaction–diffusion equation
- Discontinuous-coefficient advection–diffusion benchmark
- Two-dimensional reaction–diffusion benchmark
- Four-configuration architecture/optimizer component analysis
- Five-run statistical robustness study
- R3-PINN adaptive-sampling comparison
- Sensitivity analysis
- Inverse identification under noisy observations
- Two-dimensional cylinder-wake benchmark at q = 0.7

## Software

The experiments were implemented in Python using PyTorch and automatic differentiation.

Detailed dependencies and execution instructions are provided in `requirements.txt` and in the benchmark-specific files.

## Reproducibility

The codes are intended to reproduce the numerical experiments reported in the manuscript. Random seeds, training settings, network sizes, and benchmark parameters are specified in the corresponding scripts.

The cylinder-wake experiment uses the public `cylinder_nektar_wake.mat` CFD dataset associated with the PINN benchmark of Raissi et al.

## License

This repository is released under the MIT License.
