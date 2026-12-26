"""Where does the CNN go wrong? Writes the README's figures and the numbers behind them.

    python analyze_errors.py

Reads   checkpoints/cnn.pt, checkpoints/norm_stats.npz, custom_images/, and the
        CIFAR-10 test set (downloaded to data/ on the first run, ~170 MB)
Writes  docs/internet_cnn.png   the CNN's answer and score for every internet photo
        docs/confusion_cnn.png  confusion matrix on the 10,000 test images
        docs/mistakes_cnn.png   the wrong answers it was most sure about
        docs/cnn_errors.json    accuracy per class, confused pairs, accuracy by score

Nothing is trained or tuned here: the model was chosen on the validation split.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from src import data as D, inference as I, models as M, preprocess as pp
from src import train as T, utils as U
from src.losses import softmax

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
THRESHOLDS = (0.0, 0.5, 0.7, 0.9, 0.95, 0.99)
GREEN, RED, GRAY = "#1a7f37", "#cf222e", "#57606a"


def confusion(y, pred, num_classes: int = 10) -> np.ndarray:
    """Counts; rows = true class, columns = predicted class."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(pred)), 1)
    return cm


def confused_pairs(cm: np.ndarray, classes, top: int = 5) -> list[dict]:
    """Class pairs mixed up most often, both directions added together."""
    pairs = [{"pair": [classes[i], classes[j]], "errors": int(cm[i, j] + cm[j, i]),
              f"{classes[i]}_as_{classes[j]}": int(cm[i, j]),
              f"{classes[j]}_as_{classes[i]}": int(cm[j, i])}
             for i in range(len(classes)) for j in range(i + 1, len(classes))]
    return sorted(pairs, key=lambda p: -p["errors"])[:top]


def accuracy_by_threshold(score, correct, thresholds=THRESHOLDS) -> list[dict]:
    """Keep only answers scoring at least t: how many are left, how many are right?"""
    rows = []
    for t in thresholds:
        keep = score >= t
        rows.append({"min_score": t, "answered": float(keep.mean()),
                     "accuracy": float(correct[keep].mean()) if keep.any() else None})
    return rows


def center_square(path: Path, size: int = 200) -> np.ndarray:
    """The same square crop the model sees, before it is shrunk to 32x32."""
    with Image.open(path) as f:
        im = ImageOps.exif_transpose(f).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return np.asarray(im.crop((left, top, left + s, top + s)).resize((size, size)))


def plot_internet(batch, score, pred, classes, cols: int = 8):
    order = np.argsort(batch.labels < 0, kind="stable")       # other_* images last
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.85), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, order):
        ax.imshow(center_square(batch.paths[i]))
        truth = batch.labels[i]
        color = GRAY if truth < 0 else GREEN if pred[i] == truth else RED
        note = "no right answer" if truth < 0 else "" if pred[i] == truth else f"is a {classes[truth]}"
        ax.set_title(f"{classes[pred[i]]} {score[i]:.0%}", fontsize=10, color=color,
                     fontweight="bold", pad=4)
        ax.text(0.5, -0.04, note, fontsize=8, color=color, ha="center", va="top",
                transform=ax.transAxes)
    fig.tight_layout()
    return fig


def plot_mistakes(X_raw, y, pred, score, classes, n: int = 16, cols: int = 8):
    wrong = np.flatnonzero(pred != y)
    worst = wrong[np.argsort(-score[wrong], kind="stable")][:n]
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.95), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst):
        ax.imshow(X_raw[i], interpolation="nearest")
        ax.set_title(f"said {classes[pred[i]]}\nlabel: {classes[y[i]]}", fontsize=9)
    fig.tight_layout()
    return fig


def save(fig, name: str) -> None:
    fig.savefig(DOCS / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    from torchvision.datasets import CIFAR10

    DOCS.mkdir(exist_ok=True)
    device = U.get_device()
    stats = pp.load_norm_stats(D.STATS_PATH)
    model = M.build_model("cnn")
    T.load_checkpoint(model, ROOT / "checkpoints" / "cnn.pt", device)

    test = CIFAR10(root=str(D.DATA_DIR), train=False, download=True)
    y = np.asarray(test.targets)
    P = softmax(T.predict_logits(model, pp.to_nchw(pp.normalize(test.data, stats)), device))
    pred, score = P.argmax(1), P.max(1)
    correct = pred == y
    cm = confusion(y, pred)
    recall = cm.diagonal() / cm.sum(1)

    web = I.load_folder(ROOT / "custom_images", D.CLASSES)
    web_scores, web_preds = I.predict_all(web, stats, nets={"CNN": model}, device=device)
    web_p, web_s = web_preds["CNN"], web_scores["CNN"].max(1)
    known = web.labels >= 0

    result = {
        "test_images": len(y),
        "accuracy": float(correct.mean()),
        "errors": int((~correct).sum()),
        "accuracy_per_class": {c: float(r) for c, r in zip(D.CLASSES, recall)},
        "most_confused": confused_pairs(cm, D.CLASSES),
        "right_answer_in_top_2": float(np.mean((np.argsort(-P, 1)[:, :2] == y[:, None]).any(1))),
        "mean_score_right": float(score[correct].mean()),
        "mean_score_wrong": float(score[~correct].mean()),
        "accuracy_by_min_score": accuracy_by_threshold(score, correct),
        "internet_right": int((web_p[known] == web.labels[known]).sum()),
        "internet_labeled": int(known.sum()),
        "internet_wrong": {web.names[i]: [D.CLASSES[web_p[i]], round(float(web_s[i]), 3)]
                           for i in np.flatnonzero(known & (web_p != web.labels))},
        "internet_no_class": {web.names[i]: [D.CLASSES[web_p[i]], round(float(web_s[i]), 3)]
                              for i in np.flatnonzero(~known)},
    }
    (DOCS / "cnn_errors.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    save(plot_internet(web, web_s, web_p, D.CLASSES), "internet_cnn.png")
    save(U.plot_confusion_matrix(y, pred, D.CLASSES,
                                 title=f"CNN, 10,000 test images: {correct.mean():.1%} right"),
         "confusion_cnn.png")
    save(plot_mistakes(test.data, y, pred, score, D.CLASSES), "mistakes_cnn.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
