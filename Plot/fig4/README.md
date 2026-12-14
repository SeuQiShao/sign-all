# Fig. 4 · Robustness and scalability

Panel c plots the mutualistic-system MSE and the Chua error `sqrt(mse_dim0 + mse_dim1 + mse_dim2)` stored in `matlab_error`. Panel d uses the available observations for each system. The MM series in the missing-link panel starts at 10%.

Panel e plots missing-node percentages of 1, 5, 10, 15 and 20 in row order within each method. The `x_label` column preserves the original labels.

Run the following command from `fig4/` after installing the [plotting requirements](../requirements.txt).

```bash
python code/plot_fig4.py
```

The script writes the figures to `code/output/` relative to this directory.
