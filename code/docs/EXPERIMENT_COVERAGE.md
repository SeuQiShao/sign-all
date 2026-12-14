# Experiment guide

Paths start in the code directory. Configuration names refer to JSON files in `Sign-Robust/configs/`. A configuration describes the data and evaluation protocol. The [robustness guide](../Sign-Robust/README.md) lists the commands for expanding cases and running discovery.

| Paper location | Analysis | Code or protocol |
|---|---|---|
| Figs. 1–2, Tables S1–S3 | Basis functions, network inputs and equation discovery | `SIGN-phase/trainer.py`, `Data_generation/`, `SIGN-benchmarks/run_fig2.py` |
| Fig. 3, Tables S4–S7 | Library size and support recovery | `support_library_recovery`, `SIGN-phase` |
| Fig. 3, Tables S8–S9 | Consensus and incomplete networks | `consensus_sensitivity`, `consensus_strategies`, `structure_incompleteness` |
| Fig. 3, Tables S10–S12 | Refinement and rollout error | `phase2_refinement` |
| Fig. 4, Fig. S1 | Noise, sampling, heterogeneity and coupling | `observation_noise_sampling`, `heterogeneity_coupling` |
| Fig. 4, Figs. S2–S3, Tables S13–S14 | Basis mismatch, structure and scalability | `basis_mismatch`, `structure_incompleteness`, `imperfect_adjacency_fn_fp`, `baseline_scalability` |
| Fig. 5, Tables S15–S19 | FHN prediction | `SIGN_fhn_pred/trainer.py`, `fhn_prediction_robustness` |
| Tables S20–S21 | SIS and MM rollout and increment errors | `prediction_temporal_baselines` specifies the evaluation protocol |
| Fig. 6, Fig. S4, Tables S22–S27 | SST prediction and Fourier selection | `SIGN_sst_pred/trainer.py` and `utils_file/term_selection.py` in that package |

The prediction trainers produce forecasts. Baseline comparisons, ablations and uncertainty tables use separate analyses. See [data and software sources](../DATA_LICENSES.md) for external implementations.
