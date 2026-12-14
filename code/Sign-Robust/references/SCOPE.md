# Robustness configurations

| Configuration | Manuscript/SI location | Covered protocol |
|---|---|---|
| `support_library_recovery` | Main 2.3 / SI V.A | L1/L2/L3, clean/noise-50/sparse-200 support recovery |
| `consensus_sensitivity` | Main Fig. 3c / SI V.B | DBSCAN radius and minimum-sample sensitivity |
| `consensus_strategies` | Main Fig. 3d-e / SI V.B | DBSCAN, All, Voting, and Ward-HC aggregation |
| `phase2_refinement` | Main Fig. 3f-g / SI V.C-D | Fixed-support refinement, pruning, and Euler rollout |
| `observation_noise_sampling` | Main 2.4 / SI VI.A | SNR 30–70 dB, 1000→200 points, dt 0.01→0.05 |
| `heterogeneity_coupling` | SI VI.B | Kuramoto frequency spread and FHN coupling strength |
| `basis_mismatch` | Main Fig. 4c / SI VI.C | Mutualistic fractional and Chua piecewise nonlinearities |
| `structure_incompleteness` | Main Fig. 4d-f / SI VI.D | DSCM/RGM/RPG/SBM and missing nodes/edges |
| `imperfect_adjacency_fn_fp` | SI VI.E / Tables S9-S10 | 3 systems × 5 seeds × 16 FN/FP cells |
| `baseline_scalability` | Main Fig. 4f / SI VI.F | SIGN scalability protocol / comparison methods external |
| `fhn_prediction_robustness` | Main 2.5 / SI VII.A-B | 22,198-node bn-human partition, 2,000 steps, 30/50/70 dB |
| `prediction_temporal_baselines` | SI VII.B.4 | SIGN recursive SIS/MM prediction / comparison methods external |


DBSCAN defaults to `min_samples=2`. Where a configuration specifies only the endpoints of a heterogeneity range, supply the intermediate grid when expanding cases. See the [experiment guide](../../docs/EXPERIMENT_COVERAGE.md) for figure and table numbers.
