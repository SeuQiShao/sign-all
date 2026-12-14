# Example datasets

[The catalog](catalog.json) describes the NPZ files. Each trajectory `x` has axes `[time, node, state dimension]`. In `edge_index`, row 0 contains source nodes and row 1 contains target nodes.

- `synthetic/` contains nine small discovery examples for the [benchmark runner](../SIGN-benchmarks/README.md).
- `prediction/fhn_2d.npz` contains 200 steps on 1,000 nodes. The [FHN experiment](../SIGN_fhn_pred/README.md) uses a separate PyG input.
- [SST provenance](prediction/SST_PROVENANCE.md) and [graph metadata](prediction/sst_enso_71987.json) describe the SST record used by the [SST trainer](../SIGN_sst_pred/README.md).

Use the [generation scripts](../Data_generation/README.md) to create additional examples.
