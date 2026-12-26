"""Single preprocessing pipeline shared by CIFAR-10 and internet images.

Every image, whether it comes from the dataset or from disk, goes through:

    uint8 HWC (32x32x3)  ->  float32 in [0, 1]  ->  (x - mean) / std  per channel
                         ->  flatten (k-NN)  or  NCHW tensor (PyTorch)

The mean/std are computed on the *training split only* and saved to disk so
that test images and internet images use exactly the same statistics.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 32


# ---------------------------------------------------------------------------
# Normalization statistics
# ---------------------------------------------------------------------------
def compute_norm_stats(X_uint8: np.ndarray, chunk: int = 2000) -> dict[str, np.ndarray]:
    """Per-channel mean/std of an (N, H, W, 3) uint8 array, on the [0, 1] scale.

    Accumulated in float64 (no rounding drift over ~46M values per channel) and
    in chunks, so memory stays small instead of a 1 GB float64 copy of the data.
    """
    n = 0
    s = np.zeros(3, dtype=np.float64)
    ss = np.zeros(3, dtype=np.float64)
    for i in range(0, len(X_uint8), chunk):
        x = X_uint8[i:i + chunk].reshape(-1, 3).astype(np.float64) / 255.0
        n += len(x)
        s += x.sum(axis=0)
        ss += (x * x).sum(axis=0)
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)          # population std, as np.std
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def save_norm_stats(stats: dict[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=stats["mean"], std=stats["std"])


def load_norm_stats(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {"mean": f["mean"], "std": f["std"]}


# ---------------------------------------------------------------------------
# Core transforms (work on a single image or a batch, channels-last)
# ---------------------------------------------------------------------------
def normalize(X_uint8: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    """uint8 (..., H, W, 3) -> standardized float32 (..., H, W, 3).

    Casting to float *before* any arithmetic matters: uint8 subtraction wraps
    around silently (e.g. 3 - 5 == 254), which would corrupt L2 distances.
    """
    X = X_uint8.astype(np.float32) / 255.0
    return (X - stats["mean"]) / stats["std"]


def to_knn(X_norm: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) -> (N, H*W*3) row vectors for the k-NN classifier."""
    return np.ascontiguousarray(X_norm.reshape(X_norm.shape[0], -1), dtype=np.float32)


def to_nchw(X_norm: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) -> (N, 3, H, W), the layout PyTorch conv layers expect."""
    return np.ascontiguousarray(X_norm.transpose(0, 3, 1, 2), dtype=np.float32)


# ---------------------------------------------------------------------------
# Images from disk (Phase 5)
# ---------------------------------------------------------------------------
def load_image(path: str | Path, size: int = IMG_SIZE) -> np.ndarray:
    """Read any image file and return a uint8 (size, size, 3) array.

    - Phones often store a photo sideways with a note saying how to turn it;
      `exif_transpose` turns it upright, as photo apps do.
    - `.convert("RGB")` handles grayscale, palette and RGBA (PNG) images.
    - A centered square crop avoids stretching non-square photos, which would
      distort object shapes compared with CIFAR-10's square images.
    - Resizing uses an antialiasing filter (LANCZOS), so fine detail is
      averaged when shrinking a large photo to 32x32 instead of aliasing.
    The result then enters the same `normalize` -> `to_knn`/`to_nchw` path as
    the dataset images.
    """
    with Image.open(path) as f:                    # closes the file handle
        img = ImageOps.exif_transpose(f).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def load_image_folder(folder: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load every image in `folder` as a uint8 (N, 32, 32, 3) batch plus filenames."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)
    if not paths:
        return np.empty((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), []
    return np.stack([load_image(p) for p in paths]), [p.name for p in paths]
