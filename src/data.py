"""PathMNIST array loader."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED = 42

CLASS_NAMES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth_muscle",
    "normal_mucosa",
    "stroma",
    "tumor_epithelium",
]
CLASS_NAMES_ZH = ["脂肪", "背景", "碎屑", "淋巴细胞", "黏液", "平滑肌", "正常黏膜", "癌相关基质", "腺癌上皮"]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_arrays() -> dict[str, np.ndarray]:
    files = {k: DATA_DIR / f"{k}.npy" for k in ("X_train", "y_train", "X_test", "y_test")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"PathMNIST arrays missing: {missing}")
    arrays = {k: np.load(p) for k, p in files.items()}
    if arrays["X_train"].shape[1:] != (28, 28, 3):
        raise ValueError(f"unexpected image shape {arrays['X_train'].shape}")
    return arrays


def data_fingerprint() -> str:
    """Short hash of the raw arrays, written into every run record."""
    h = hashlib.sha256()
    for k in ("X_train", "y_train", "X_test", "y_test"):
        h.update((DATA_DIR / f"{k}.npy").read_bytes())
    return h.hexdigest()[:12]


def splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    a = load_arrays()
    X_tr, X_val, y_tr, y_val = train_test_split(
        a["X_train"], a["y_train"], test_size=0.1, stratify=a["y_train"], random_state=SEED
    )
    return {"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (a["X_test"], a["y_test"])}


def prep(x_uint8: torch.Tensor, size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """uint8 NHWC batch -> float NCHW on device, resized and ImageNet-normalised.

    Done per batch so the 32k-image set stays as uint8 (75 MB) instead of a
    ~5 GB float tensor at 112 px.
    """
    t = x_uint8.to(device).permute(0, 3, 1, 2).float() / 255.0
    if size != t.shape[-1]:
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return (t - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


def loaders(batch_size: int, limit: int | None = None) -> dict[str, DataLoader]:
    out = {}
    for name, (X, y) in splits().items():
        if limit and name == "train":
            X, y = X[:limit], y[:limit]
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)))
        out[name] = DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                               generator=torch.Generator().manual_seed(SEED))
    return out
