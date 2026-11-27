"""CIFAR-10 loading, train/val/test splits, and model-specific views of the data.

Typical use:

    data = prepare_cifar10()                  # downloads once, splits, normalizes
    Xtr, ytr, Xte, yte = knn_subset(data)     # flat (N, 3072) arrays for k-NN
    loaders = make_loaders(data)              # PyTorch DataLoaders for the NN
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import preprocess as pp

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
NUM_CLASSES = len(CLASSES)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STATS_PATH = PROJECT_ROOT / "checkpoints" / "norm_stats.npz"


# ---------------------------------------------------------------------------
# Raw loading
# ---------------------------------------------------------------------------
def load_cifar10_raw(root: str | Path = DATA_DIR):
    """Return uint8 (N, 32, 32, 3) images and int64 labels for train and test.

    torchvision is only used to download/unpickle the official archive; all
    further processing is plain NumPy.
    """
    from torchvision.datasets import CIFAR10

    train = CIFAR10(root=str(root), train=True, download=True)
    test = CIFAR10(root=str(root), train=False, download=True)
    return (
        train.data, np.asarray(train.targets, dtype=np.int64),
        test.data, np.asarray(test.targets, dtype=np.int64),
    )


def train_val_split(X, y, num_val: int = 5000, seed: int = 0):
    """Stratified split: the same number of validation images per class."""
    rng = np.random.default_rng(seed)
    per_class = num_val // NUM_CLASSES
    val_idx = np.concatenate([
        rng.choice(np.flatnonzero(y == c), per_class, replace=False)
        for c in range(NUM_CLASSES)
    ])
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False
    train_idx = rng.permutation(np.flatnonzero(mask))
    val_idx = rng.permutation(val_idx)
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


# ---------------------------------------------------------------------------
# Prepared dataset container
# ---------------------------------------------------------------------------
@dataclass
class CIFAR10Data:
    """All splits kept as raw uint8 (for display) plus normalized float32 HWC."""
    X_train_raw: np.ndarray
    y_train: np.ndarray
    X_val_raw: np.ndarray
    y_val: np.ndarray
    X_test_raw: np.ndarray
    y_test: np.ndarray
    stats: dict

    def __post_init__(self):
        self.X_train = pp.normalize(self.X_train_raw, self.stats)
        self.X_val = pp.normalize(self.X_val_raw, self.stats)
        self.X_test = pp.normalize(self.X_test_raw, self.stats)

    def summary(self) -> str:
        lines = [f"{'split':<6} {'images':>15} {'labels':>8} {'dtype':>8}"]
        for name in ("train", "val", "test"):
            X, y = getattr(self, f"X_{name}"), getattr(self, f"y_{name}")
            lines.append(f"{name:<6} {str(X.shape):>15} {len(y):>8} {str(X.dtype):>8}")
        lines.append(f"mean (RGB) = {np.round(self.stats['mean'], 4)}")
        lines.append(f"std  (RGB) = {np.round(self.stats['std'], 4)}")
        return "\n".join(lines)


def prepare_cifar10(num_val: int = 5000, seed: int = 0,
                    root: str | Path = DATA_DIR,
                    stats_path: str | Path = STATS_PATH) -> CIFAR10Data:
    """Download, split into train/val/test, compute train-only stats, normalize.

    The stats are written to `stats_path` so the internet-image pipeline
    (Phase 5) can reload exactly the same mean/std later.
    """
    X_tr, y_tr, X_te, y_te = load_cifar10_raw(root)
    X_tr, y_tr, X_val, y_val = train_val_split(X_tr, y_tr, num_val, seed)
    stats = pp.compute_norm_stats(X_tr)          # train split only, no leakage
    pp.save_norm_stats(stats, stats_path)
    return CIFAR10Data(X_tr, y_tr, X_val, y_val, X_te, y_te, stats)


# ---------------------------------------------------------------------------
# k-NN view: flat row vectors, optionally subsampled
# ---------------------------------------------------------------------------
def knn_subset(data: CIFAR10Data, num_train: int = 5000, num_test: int = 500,
               seed: int = 0, return_indices: bool = False):
    """Random subsets flattened to (N, 3072) float32.

    A full 50k x 10k distance matrix is 2 GB in float32 and makes 5-fold
    cross-validation impractically slow, so k-NN uses a subset (as in CS231n).
    With `return_indices=True` the chosen train/test indices are also returned,
    so the neural networks can be scored on exactly the same test images.
    """
    rng = np.random.default_rng(seed)
    tr = rng.choice(len(data.y_train), num_train, replace=False)
    te = rng.choice(len(data.y_test), num_test, replace=False)
    out = (pp.to_knn(data.X_train[tr]), data.y_train[tr],
           pp.to_knn(data.X_test[te]), data.y_test[te])
    return out + (tr, te) if return_indices else out


# ---------------------------------------------------------------------------
# PyTorch view: NCHW tensors with optional augmentation
# ---------------------------------------------------------------------------
class CIFARTensorDataset(Dataset):
    """Holds a normalized NCHW tensor; applies crop+flip augmentation if asked.

    Augmentation is done after normalization, so the zero padding used by the
    random crop corresponds to the dataset mean color rather than black.
    """

    def __init__(self, X_norm_hwc: np.ndarray, y: np.ndarray, augment: bool = False,
                 pad: int = 4):
        self.X = torch.from_numpy(pp.to_nchw(X_norm_hwc))
        self.y = torch.from_numpy(y)
        self.augment = augment
        self.pad = pad

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            if torch.rand(1).item() < 0.5:
                x = x.flip(-1)                               # horizontal flip
            p = self.pad
            x = torch.nn.functional.pad(x, (p, p, p, p))     # random 32x32 crop
            dx, dy = torch.randint(0, 2 * p + 1, (2,)).tolist()
            x = x[:, dy:dy + 32, dx:dx + 32]
        return x, self.y[i]


def make_loaders(data: CIFAR10Data, batch_size: int = 128, augment: bool = True,
                 num_workers: int = 0, seed: int = 0,
                 pin_memory: bool = False) -> dict[str, DataLoader]:
    """Train (shuffled, augmented), val and test DataLoaders.

    On a GPU machine use e.g. num_workers=2, pin_memory=True so augmentation
    runs in background processes while the GPU trains.
    """
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=pin_memory,
              persistent_workers=num_workers > 0)
    return {
        "train": DataLoader(CIFARTensorDataset(data.X_train, data.y_train, augment),
                            batch_size=batch_size, shuffle=True, generator=g,
                            drop_last=True, **kw),
        "val": DataLoader(CIFARTensorDataset(data.X_val, data.y_val), batch_size=512, **kw),
        "test": DataLoader(CIFARTensorDataset(data.X_test, data.y_test), batch_size=512, **kw),
    }
