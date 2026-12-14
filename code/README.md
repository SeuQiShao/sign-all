# SIGN code

Run the following checks from this directory after installing `requirements.txt` in an environment with PyTorch and PyTorch Geometric.

```bash
python SIGN-phase/scripts/verify_package.py
python Sign-Robust/scripts/validate_configs.py
```

## Equation discovery

Start with the [Fig. 2 examples](SIGN-benchmarks/README.md) for a small dataset. The runner uses [SIGN-phase](SIGN-phase/README.md) for support recovery and coefficient refinement. The [robustness configurations](Sign-Robust/README.md) define the parameter grids and evaluation settings. See the [experiment guide](docs/EXPERIMENT_COVERAGE.md) for individual figures and tables.

## Data and forecasting

The [dataset catalog](SIGN-data/README.md) lists time-major NPZ examples. [Data generation](Data_generation/README.md) covers simulation and format conversion. See [empirical networks](Empirical_networks/README.md) for external graph inputs.

The [FHN](SIGN_fhn_pred/README.md) and [SST](SIGN_sst_pred/README.md) trainers use PyTorch Geometric records. The SST trainer supports a full model, grouped Fourier elimination and continued training. See [data licenses](DATA_LICENSES.md) before redistributing input data.
