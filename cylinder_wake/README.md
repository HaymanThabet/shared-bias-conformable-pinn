# Cylinder-wake benchmark

This experiment compares three methods for reconstructing a two-dimensional
cylinder wake at `q = 0.7`: a standard PINN trained with Adam, R3-PINN trained
with Adam, and a shared-bias PINN trained with Adam–vCFGD. Each method uses
the same observation and test sets within each case: clean data, fewer
observations, or 1% noise.

## Data

The velocity and pressure data come from the
[PINNs repository of Raissi et al.](https://github.com/maziarraissi/PINNs/blob/master/main/Data/cylinder_nektar_wake.mat).
The dataset is not included in this release. On a normal run, the script looks
for `cylinder_nektar_wake.mat` beside the Python file. If it is missing, the
script tries to download it from the original repository.

To download the data manually, follow the link above and choose **Download raw file**.
Place the file beside the script or pass its location with `--data`.

## Run

From the root of the repository, install the dependencies and run all nine
comparisons:

```bash
python -m pip install -r requirements.txt
python cylinder_wake/cylinder_wake_q07.py
```

To run only the shared-bias method with noisy observations:

```bash
python cylinder_wake/cylinder_wake_q07.py --method proposed --case noise1
```

For a short installation check, use an existing copy of the dataset. The
check skips downloads and runs only a few training steps. Its output is not
comparable to the results in the paper.

```bash
python cylinder_wake/cylinder_wake_q07.py --data "path/to/cylinder_nektar_wake.mat" --smoke-test --output-dir wake_check
```

The full run writes the comparison table to
`cylinder_wake/Benchmark6_CylinderWake_Q07_FINAL_ALL_REGIMES_RESULTS/` and
the clean-case figures to `cylinder_wake/Figs/`. Use `--help` for other options.
