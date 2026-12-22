"""Classify your own photos with the trained CNN (or the MLP).

    python predict.py photo.jpg
    python predict.py custom_images/*.jpg --model mlp --top 2

The model always answers with one of the 10 CIFAR-10 classes, even for a photo
of something else.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import UnidentifiedImageError

from src import models as M, preprocess as pp, train as T, utils as U
from src.data import CLASSES, STATS_PATH
from src.losses import softmax

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def load_model(name: str = "cnn", device="cpu"):
    model = M.build_model(name)
    T.load_checkpoint(model, CHECKPOINTS / f"{name}.pt", device)
    return model


def classify(paths, model, device="cpu") -> np.ndarray:
    """(N, 10) class probabilities, with the preprocessing used in training."""
    raw = np.stack([pp.load_image(p) for p in paths])
    X = pp.to_nchw(pp.normalize(raw, pp.load_norm_stats(STATS_PATH)))
    return softmax(T.predict_logits(model, X, device))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Classify photos into the 10 CIFAR-10 classes.")
    ap.add_argument("images", nargs="+", help="image files (wildcards work)")
    ap.add_argument("--model", choices=("cnn", "mlp"), default="cnn")
    ap.add_argument("--top", type=int, default=3, help="how many classes to show")
    args = ap.parse_args(argv)

    # PowerShell and cmd pass wildcards through unexpanded
    paths = [p for a in args.images for p in (sorted(glob.glob(a)) or [a])]
    device = U.get_device()
    model = load_model(args.model, device)
    for path in paths:
        try:
            probs = classify([path], model, device)[0]
        except FileNotFoundError:
            ap.error(f"no such file: {path}")
        except UnidentifiedImageError:
            ap.error(f"not an image: {path}")
        best = np.argsort(-probs)[:args.top]
        print(f"{Path(path).name}: " + ", ".join(f"{CLASSES[c]} {probs[c]:.1%}" for c in best))


if __name__ == "__main__":
    main()
