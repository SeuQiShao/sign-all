"""Load the single SST graph without writing into shared data directories."""
from pathlib import Path
import torch

TRAIN = 96


def load_file(path):
    # The original PyG graph and historical SIGN files contain Python objects.
    # Only load trusted files. Older torch releases predate weights_only.
    import inspect
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **options)


def load_sst(root, num_atoms):
    path = Path(root) / "raw/data1.pt"
    if path.is_file():
        graph, = load_file(path)
    else:
        graph, slices = load_file(Path(root) / "processed/geometric_data_processed.pt")
        if slices and len(slices["x"]) != 2:
            raise ValueError("Expected a single SST graph")
    from torch_geometric.data import Batch
    full = Batch.from_data_list([graph])
    full.t = full.t.flatten()
    if full.x.shape != (num_atoms, 120, 1) or full.t.numel() != 120:
        raise ValueError("Expected x of shape [num_atoms,120,1] and 120 time coordinates")
    train = full.x[:, :TRAIN]
    mean, std = train.mean(), train.std()
    if not torch.isfinite(std) or std <= 0:
        raise ValueError("Invalid training standard deviation")
    full.x = (full.x - mean) / std
    return full, mean.item(), std.item()
