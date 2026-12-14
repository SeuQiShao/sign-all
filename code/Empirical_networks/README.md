# Empirical networks

The study includes the voles social network, human and mouse gene-regulatory networks,
human and fly brain networks, the GitHub collaboration network, and Catster.
The manuscript's Data Availability statement directs readers to the Network
Repository and the Stanford Large Network Dataset Collection (SNAP); the
manuscript references these sources as [33], [41]–[44] and the SI gives the
repository citations as [S10] and [S13]. Download each dataset from its
original repository, verify its individual terms and citation, and pass the
local file to `Data_generation/prepare_empirical_networks.py`.

The preparation utility accepts whitespace- or comma-separated edge lists and
can normalize indexing, directedness, weights, and self-loops. For example:

```powershell
python Data_generation/prepare_empirical_networks.py `
  --source path/to/downloaded/network.edges `
  --out Empirical_networks/processed/network.npz `
  --one-indexed --undirected --expand-undirected
```

The large FHN experiment uses the `bn-human` network and the existing
partition workflow to select 22,198 nodes. That source data and its partition
output must be obtained externally. The FHN trainer's staging requirements are
in [`../SIGN_fhn_pred/README.md`](../SIGN_fhn_pred/README.md).

See [SST provenance](../SIGN-data/prediction/SST_PROVENANCE.md) for the ocean temperature graph.
