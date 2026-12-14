# Fig. 2 benchmark runner

The runner uses [SIGN-phase](../SIGN-phase/README.md) with the L1 library and the `trig_exp_v2` basis for clean trajectories.

- trajectories are stored as `x=[time,node,state_dimension]`;
- graph edges use `edge_index[0] -> edge_index[1]`;
- self and graph-coupling terms are evaluated with dimension-aware libraries;
- multidimensional discovery equations are fitted one coordinate at a time;
- derivatives are estimated with the same five-point finite-difference stencil
  used by the canonical phase implementation;
- Phase-II cannot add terms that were absent from the Phase-I support mask.

## Quick start

Run from the `code` directory after installing `requirements.txt` (or this
package's smaller `requirements.txt`):

```powershell
python SIGN-benchmarks/run_fig2.py `
  --data-root SIGN-data/synthetic `
  --output SIGN-benchmarks/output/fig2
```

To fit one trajectory with the same two phases:

```powershell
python SIGN-benchmarks/trainer.py `
  --data SIGN-data/synthetic/fhn_2d.npz `
  --output SIGN-benchmarks/output/fhn_compact `
  --device cpu
```

Each output directory contains converted canonical data, Phase-I and Phase-II
outputs, and a `manifest.json` recording the fixed library and settings. Use
`SIGN-phase` directly for the primary algorithm workflow, and use
`Sign-Robust` for robustness matrices and wide-library or ablation studies.
