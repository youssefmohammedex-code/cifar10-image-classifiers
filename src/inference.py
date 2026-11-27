"""Phase 5: run every trained classifier on images from disk (e.g. the internet).

The images go through exactly the same steps as the CIFAR-10 data:

    file -> load_image (RGB, center square crop, resize to 32x32, uint8)
         -> normalize with the *saved training* mean/std
         -> to_knn (flat 3072 rows)  /  to_nchw (PyTorch tensors)

File naming convention in `custom_images/`:
    <class>_<anything>.<ext>   e.g. cat_01.jpg, truck_red.png  -> labeled
    other_<anything>.<ext>     e.g. other_person.jpg          -> out of distribution
The class is read from the text before the first underscore.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import preprocess as pp
from .losses import softmax


@dataclass
class ImageBatch:
    paths: list[Path]
    raw: np.ndarray                       # uint8 (N, 32, 32, 3), what the models see
    labels: np.ndarray                    # int (N,), -1 = no CIFAR-10 class
    names: list[str] = field(default_factory=list)


def parse_label(filename: str, classes) -> int:
    """'cat_01.jpg' -> index of 'cat'; anything not a CIFAR-10 class -> -1."""
    prefix = Path(filename).stem.split("_")[0].lower()
    return list(classes).index(prefix) if prefix in classes else -1


def load_folder(folder: str | Path, classes) -> ImageBatch:
    raw, names = pp.load_image_folder(folder)
    paths = [Path(folder) / n for n in names]
    labels = np.array([parse_label(n, classes) for n in names], dtype=np.int64)
    return ImageBatch(paths, raw, labels, names)


def predict_all(batch: ImageBatch, stats: dict, knn=None, k: int = 1,
                nets: dict | None = None, device="cpu"):
    """Run every model; return (scores, preds), both keyed by model name.

    scores[name]: (N, C) values in [0, 1]. k-NN gives vote fractions, the
        networks give softmax probabilities, so they can be shown side by side.
    preds[name]: (N,) top-1 predictions. For k-NN these come from `predict`,
        so vote ties are broken by the nearest neighbor exactly as in Phase 2
        (an argmax over vote fractions would silently use the lowest label).
    """
    X = pp.normalize(batch.raw, stats)                       # same stats as training
    scores, preds = {}, {}
    if knn is not None:
        name = f"k-NN (k={k})"
        X_flat = pp.to_knn(X)
        scores[name] = knn.predict_proba(X_flat, k=k)
        preds[name] = knn.predict(X_flat, k=k)
    if nets:
        from .train import predict_logits                    # torch only needed here
        for name, model in nets.items():
            scores[name] = softmax(predict_logits(model, pp.to_nchw(X), device))
            preds[name] = scores[name].argmax(1)
    return scores, preds


def accuracy_table(batch: ImageBatch, preds: dict[str, np.ndarray]) -> dict[str, float]:
    """Accuracy on the images whose filename names a CIFAR-10 class."""
    known = batch.labels >= 0
    if not known.any():
        return {}
    return {name: float(np.mean(p[known] == batch.labels[known])) for name, p in preds.items()}
