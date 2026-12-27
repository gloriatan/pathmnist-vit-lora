"""Convert an official PathMNIST archive to the local input format."""
import sys
from pathlib import Path
import numpy as np

out = Path("data")
out.mkdir(exist_ok=True)
with np.load(sys.argv[1], allow_pickle=False) as archive:
    for split in ("train", "test"):
        for prefix, suffix in (("X", "images"), ("y", "labels")):
            x = archive[f"{split}_{suffix}"]
            with (out / f"{prefix}_{split}.npy").open("xb") as f:
                np.save(f, x.reshape(-1) if prefix == "y" else x)
