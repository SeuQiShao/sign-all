# Sea surface temperature data

Download [data1.pt](https://github.com/SeuQiShao/sign-all/releases/download/SSTdata/data1.pt) from the [SSTdata release](https://github.com/SeuQiShao/sign-all/releases/tag/SSTdata). The source archive includes the same file under `SIGN_sst_pred/SIGN_data/enso_71987/raw/`. See [graph metadata](sst_enso_71987.json) for the SHA-256 digest.

The graph derives from [SSTG version 1.0](https://doi.org/10.5281/zenodo.4419804), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite Cao, M. et al., “A new global gridded sea surface temperature data product based on multisource data,” *Earth System Science Data* **13**, 2111–2134 (2021). The original attribution and license apply to the derived data.

The PyTorch Geometric record contains 71,987 sites and 120 monthly states. The trainer estimates the normalization from states 0–95. State 0 initializes the full rollout. Fig. 6 and Fig. S4 display states 1–119, covering 95 training months and 24 test months. The separate 24-month forecast starts from observed state 95.

Use [the SST trainer](../../SIGN_sst_pred/README.md) for prediction. `Data_generation/prepare_sst_dataset.py` converts a graph to the time-major NPZ format for analysis.
