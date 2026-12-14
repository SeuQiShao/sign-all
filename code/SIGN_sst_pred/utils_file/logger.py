"""Record runtime and input provenance alongside each model."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch
import torch_geometric


def record_run(args, mean, std):
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = None
    files = [root / "trainer.py", *root.glob("model/*.py"), *root.glob("utils_file/*.py")]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    config = {k: v for k, v in vars(args).items() if k != "T_max_k"}
    info = dict(args=config, command=sys.argv, git=revision or None, source_sha256=hashes,
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                pyg=torch_geometric.__version__, train_mean=mean, train_std=std)
    if args.before_checkpoint:
        info["before_sha256"] = hashlib.sha256(args.before_checkpoint.read_bytes()).hexdigest()
    (args.output / "run.json").write_text(json.dumps(info, default=str, indent=2))
