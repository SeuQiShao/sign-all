# FHN prediction

For Fig. 5 the FitzHugh–Nagumo trainer splits each time series into 20 segments. It fits the first 16 and evaluates autonomous predictions on the remaining four.

## Input

Prepare the 22,198-node partition described in [empirical networks](../Empirical_networks/README.md). Use the original `bn-human` filename with `data/generate_dataset.py --file_path` to enable partitioning. The generated directory contains `raw/data_1.pt` for one sample, a saved list of PyTorch Geometric graphs with `x`, `edge_index`, `t` and `para`. Use trusted graph files. The first load creates a processed cache.

## Run

From this directory, set `--root` to the parent directory of `raw/`. Match the time grid to the data. For the 2,000-step FHN record, use the following argument pattern.

```bash
python trainer.py --root /path/to/fhn --ode_model FHN --network from_file --dims 2 --num_atoms 22198 --time_stamp 2000
```

Use `--time_interval` to set the sampling interval. The trainer uses the first visible GPU by default. Checkpoints and run logs are written under `logs/`. When saving is enabled, sampled trajectories and `result.log` are written in the working directory.

See the [study settings](../Sign-Robust/configs/fhn_prediction_robustness.json) for noise levels and evaluation metrics.
