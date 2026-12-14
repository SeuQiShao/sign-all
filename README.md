# SIGN

SIGN identifies governing equations for network dynamics. Phase I selects a sparse set of candidate terms. Phase II refines their coefficients and can prune weak terms.

## Getting started

Use Python 3.10 or later. From the repository root, set up a compatible PyTorch and PyTorch Geometric environment and run the package checks.

```bash
python -m pip install -r code/requirements.txt
cd code
python SIGN-phase/scripts/verify_package.py
python Sign-Robust/scripts/validate_configs.py
```

| Task | Entry point |
|---|---|
| Identify equations | [SIGN-phase](code/SIGN-phase/README.md) |
| Run a small example | [Fig. 2 benchmarks](code/SIGN-benchmarks/README.md) |
| Explore experimental settings | [Experiment guide](code/docs/EXPERIMENT_COVERAGE.md) |
| Forecast FHN dynamics | [Partitioned prediction](code/SIGN_fhn_pred/README.md) |
| Forecast SST, select Fourier groups and continue training | [SST prediction](code/SIGN_sst_pred/README.md) |
| Redraw the six main and four supplementary figures | [Figure scripts and data](Plot/README.md) |

The [example datasets](code/SIGN-data/README.md) support small runs. Download the full SST graph from the [SSTdata release](https://github.com/SeuQiShao/sign-all/releases/tag/SSTdata). The plotting scripts use their own CSV files and run independently of training.

See the [software license](LICENSE), [data sources and terms](code/DATA_LICENSES.md) and [citation metadata](code/CITATION.cff).
