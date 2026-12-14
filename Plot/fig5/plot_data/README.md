# FHN plot data

- `trajectory_snr_*.csv` contains 20 segments of 99 time steps, with observed and predicted values for both state dimensions.
- `node_mse_snr_*.csv` gives 44,396 node-component errors per level. The column `log_mse` is the natural logarithm of `mse_all`.
- `horizon_error_snr*.csv` gives 98 horizons for each of three methods. Panel d plots `mean_rmse`. The uncertainty columns are in MSE units.
- `model_comparison.csv` gives RMSE and fractional MAPE at 30 and 50 dB. Panel e multiplies MAPE by 100. `OURS` denotes SIGN. The external graph forecasting models use the [STG4Traffic benchmark](https://github.com/trainingl/STG4Traffic).
