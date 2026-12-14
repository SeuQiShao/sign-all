# SIGN SST prediction

This folder contains the SST experiment for Fig. 6 and Supplementary Information VII.C–D. The same `trainer.py` runs SIGN (Before) and the optional Fourier group selection and continued training for SIGN (After). The experiment uses a single graph of 71,987 sites, with 96 monthly training observations and 24 held-out months.

## Quick start

Use a compatible PyTorch and PyTorch Geometric environment with the dependencies in `requirements.txt`. Run these commands inside `SIGN_sst_pred/`. Each run needs a new output directory. Omit `--output` to use a timestamped folder under `logs/`. The trainer uses a single visible CUDA device when available. Select it through `CUDA_VISIBLE_DEVICES` or `--GPU_to_use`.

Train the full model and forecast with SIGN (Before).

```bash
python trainer.py --seed 5 --output logs/before5
```

Start from the saved Before model, select terms, continue training and forecast with SIGN (After).

```bash
python trainer.py --before-checkpoint logs/before5/before.pt --select-terms --output logs/after5
```

Alternatively, run both stages from scratch in one command. Both checkpoints are saved and the final model supplies the prediction files.

```bash
python trainer.py --seed 5 --select-terms --output logs/both5
```

To inspect the selection path without any further training or forecasting, use a complete Before checkpoint.

```bash
python trainer.py --before-checkpoint logs/before5/before.pt --selection-only --no_cuda --output logs/path5
```

The study uses seeds 5 through 9 independently. A supplied checkpoint determines the seed and basis. An explicitly supplied seed must match. Historical full checkpoints with `args`, `periods`, `model_state_dict`, `f_mask` and `c_mask` are supported. A decoder-only file lacks the fitted masks and periods. Load only trusted PyTorch data and checkpoints.

## Method

1. **SIGN (Before).** The original SST preprocessing, FFT library, sparse Phase I and DGSI decoder are used. The default `--k_num 40` includes the DC bin. Phase II minimizes autoregressive trajectory MSE on states 1–95 from state 0. The study schedule uses Adam at 0.005 for 500 epochs followed by 200 epochs with StepLR. Use `--before-decay-epochs 0` for the previous submission's 500-epoch budget.
2. **Candidate term selection.** In `utils_file/term_selection.py`, an active coefficient has absolute value above 1e-4 after masking. The selector groups active sine and cosine terms by period and fixes the active state, time-polynomial and coupling support. It uses 95 forward differences of the standardized training observations. Each candidate deletion refits **all** remaining coefficients and is scored by the increase in squared residual norm divided by squared derivative norm. The least costly group is removed at each step. A scaled Gram matrix and eigensolve implement the refits without materializing the full design matrix. The path continues to zero for diagnostics.
3. **Group count.** The default `--keep-groups 2` takes the two-group support from that path, following the 2-to-1 error jump in SI Table S25. Frequency identities are inferred separately for every run. Set another positive count to inspect another point. The optional `--auto-groups` is an exploratory heuristic outside the paper protocol. It stops before the largest positive excess of a deletion cost over the maximum of preceding costs, excluding removal of the last group. If no excess is positive it keeps one group. With at most two candidates it keeps all available groups.
4. **SIGN (After).** The compact decoder copies the trained paired weights and effective masks of retained terms. Each selected frequency gets both sine and cosine. A missing partner starts at zero effective coefficient. Dropped frequencies have no parameters in the compact model. The least-squares estimates are used only for scoring. A fresh Adam optimizer runs 500 epochs on the projected model, then 200 decay epochs. Both Before and After use the same `utils_file/phase_two.py`. Each decay stage restores the best constant-rate weights, masks and Adam state, then multiplies the learning rate by 0.9 every 20 epochs. The best checkpoint is chosen using training MSE only. Soft attenuation remains active within the allowed support.

Use `--epochs`, `--before-decay-epochs`, `--refine-epochs` and `--refine-decay-epochs` to change the four budgets. A short functional check from a trained checkpoint is shown below. It does not reproduce the full study.

```bash
python trainer.py --before-checkpoint logs/before5/before.pt --select-terms --refine-epochs 2 --refine-decay-epochs 2 --lr_decay 1 --no-save --output logs/check5
python -m unittest discover -s tests -v
```

## Data and files

Use `SIGN_data/enso_71987/raw/data1.pt` from the source archive or download `data1.pt` from the [SSTdata release](https://github.com/SeuQiShao/sign-all/releases/tag/SSTdata) and place it at that path. Pass `--root /path/to/enso_71987` for an external copy. The loader reads the single PyG graph directly and can also read an existing `processed/geometric_data_processed.pt` if the raw file is absent. It does not modify either input. The global mean and sample standard deviation are estimated from states 0–95 only. For the parent repository's source attribution and licence information, see `../SIGN-data/prediction/SST_PROVENANCE.md` and `../DATA_LICENSES.md`.

| Output | Contents |
| --- | --- |
| `run.json`, `train.log` | Arguments, runtime, source hashes, normalization and progress for trained stages |
| `before.pt`, `after.pt` | Best model for each trained stage, including periods, masks and optimizer state |
| `*_stage1.pt` | Best constant-rate checkpoint when decay is enabled |
| `selection.json` | Zero-based period indices in Before, cycles/year, full elimination path, normalized errors, selected support and marginal cost ratio |
| `result.log` | Equation from the final model |
| `forecast_24.csv` | 24 × 71,987 prediction in the original SST units, starting from observed state 95 with the original time coordinates |
| `true_enso_dim_0.csv`, `pred_enso_dim_0.csv` | Standardized states 1–119 and free rollout initialized at state 0 |
| `enso_xy.csv`, `fftx_enso.csv` | Coordinates and training FFT magnitudes (FFT exported when computed) |

Use `--no-save` to skip CSV exports. Checkpoints and selection diagnostics are still written. Baseline comparisons, bootstrap summaries and paper tables are outside this trainer.
