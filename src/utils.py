"""Reproducibility helpers and plotting utilities shared by all phases."""
from __future__ import annotations

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int = 0) -> None:
    """Seed Python, NumPy and PyTorch so notebook runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def show_class_samples(X_raw, y, classes, per_class: int = 8, seed: int = 0):
    """Grid of `per_class` random training images for each class (rows = classes)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(classes), per_class,
                             figsize=(per_class * 1.1, len(classes) * 1.1))
    for c, name in enumerate(classes):
        idx = rng.choice(np.flatnonzero(y == c), per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(X_raw[i])
            ax.axis("off")
        axes[c, 0].text(-4, 16, name, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_class_distribution(splits: dict, classes):
    """Bar chart of how many images per class each split contains."""
    fig, ax = plt.subplots(figsize=(9, 3))
    width = 0.8 / len(splits)
    x = np.arange(len(classes))
    for k, (name, y) in enumerate(splits.items()):
        counts = np.bincount(y, minlength=len(classes))
        ax.bar(x + k * width, counts, width, label=name)
    ax.set_xticks(x + width * (len(splits) - 1) / 2, classes, rotation=30)
    ax.set_ylabel("images")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_cv_results(results: dict, title: str = "k-NN 5-fold cross-validation"):
    """Each fold's accuracy as dots plus mean +- std error bars, against k."""
    ks = np.array(sorted(results))
    acc = np.stack([results[k] for k in ks])             # (num_k, num_folds)
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in range(acc.shape[1]):
        ax.scatter(ks, acc[:, f], s=12, color="0.6", zorder=1)
    ax.errorbar(ks, acc.mean(1), yerr=acc.std(1), marker="o", capsize=3, zorder=2,
                label="mean +- std")
    best = ks[np.argmax(acc.mean(1))]
    ax.axvline(best, ls="--", color="tab:red", lw=1, label=f"best k = {best}")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("k")
    ax.set_ylabel("validation accuracy")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_distance_matrix(dists, y_test, y_train, max_rows: int = 200, max_cols: int = 1000):
    """Test x train distance matrix, rows/columns sorted by class, as an image.

    Sorting by class exposes block structure (if any); bright rows/columns
    are images far from almost everything (e.g. unusual colors/brightness).
    """
    r = np.argsort(y_test[:max_rows], kind="stable")
    c = np.argsort(y_train[:max_cols], kind="stable")
    fig, ax = plt.subplots(figsize=(9, 3))
    im = ax.imshow(dists[:max_rows, :max_cols][r][:, c], aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="L2 distance")
    ax.set_xlabel("training images (sorted by class)")
    ax.set_ylabel("test images\n(sorted by class)")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, classes, title: str = "", normalize: bool = True):
    """Confusion matrix; rows = true class, columns = predicted class."""
    C = len(classes)
    cm = np.zeros((C, C), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    shown = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax)
    for i in range(C):
        for j in range(C):
            v = shown[i, j]
            ax.text(j, i, f"{v:.2f}" if normalize else str(v), ha="center", va="center",
                    fontsize=7, color="white" if v > 0.5 * shown.max() else "black")
    ax.set_xticks(range(C), classes, rotation=45, ha="right")
    ax.set_yticks(range(C), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title or f"accuracy = {np.trace(cm) / cm.sum():.3f}")
    fig.tight_layout()
    return fig


def plot_history(histories: dict):
    """Loss and accuracy curves (train dashed, val solid) for several models."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (name, h), color in zip(histories.items(), plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        for ax, key in zip(axes, ("loss", "acc")):
            ax.plot(ep, h[f"train_{key}"], "--", color=color, label=f"{name} train")
            ax.plot(ep, h[f"val_{key}"], "-", color=color, label=f"{name} val")
    axes[0].set_ylabel("cross-entropy loss")
    axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_score_comparison(images_raw, y_true, knn_proba, nn_proba, classes,
                          n: int = 6, nn_name: str = "CNN"):
    """Per image: the picture, k-NN vote fractions and NN softmax side by side."""
    fig, axes = plt.subplots(n, 2, figsize=(9, 1.6 * n),
                             gridspec_kw={"width_ratios": [1, 4]})
    x = np.arange(len(classes))
    for i in range(n):
        axes[i, 0].imshow(images_raw[i])
        axes[i, 0].axis("off")
        axes[i, 0].set_title(classes[y_true[i]], fontsize=8)
        ax = axes[i, 1]
        ax.bar(x - 0.2, knn_proba[i], 0.4, label="k-NN votes")
        ax.bar(x + 0.2, nn_proba[i], 0.4, label=f"{nn_name} softmax")
        ax.set_ylim(0, 1)
        ax.set_xticks(x, classes if i == n - 1 else [""] * len(classes),
                      rotation=30, fontsize=8)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_internet_predictions(batch, scores: dict, preds: dict, classes, top: int = 3):
    """One row per image: original photo, the 32x32 model input, top-k per model.

    The model's actual prediction is listed first, then the next-highest
    scores. Each line is green when the prediction matches the label in the
    filename, red when it does not, and black for out-of-distribution images.
    """
    from PIL import Image

    n = len(batch.names)
    fig, axes = plt.subplots(n, 3, figsize=(11, 1.9 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1.3, 1, 3.2]})
    for i in range(n):
        with Image.open(batch.paths[i]) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            axes[i, 0].imshow(np.asarray(im))
        truth = classes[batch.labels[i]] if batch.labels[i] >= 0 else "not a CIFAR-10 class"
        axes[i, 0].set_title(f"{batch.names[i]}\n(true: {truth})", fontsize=8)
        axes[i, 1].imshow(batch.raw[i], interpolation="nearest")
        axes[i, 1].set_title("32x32 model input", fontsize=8)
        ax = axes[i, 2]
        for j, (name, P) in enumerate(scores.items()):
            p = preds[name][i]
            rest = [c for c in np.argsort(-P[i], kind="stable") if c != p]
            order = [p] + rest[:top - 1]
            text = ", ".join(f"{classes[c]} {P[i, c]:.2f}" for c in order)
            color = "black" if batch.labels[i] < 0 else \
                ("tab:green" if order[0] == batch.labels[i] else "tab:red")
            ax.text(0, 0.8 - j * 0.3, f"{name}: {text}", fontsize=9, color=color,
                    transform=ax.transAxes, va="center")
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    return fig


def plot_internet_compact(batch, preds: dict, classes, cols: int = 6, short=None):
    """Compact grid for the report: each photo with every model's top-1 guess.

    Guesses are green when correct, red when wrong, black for other_* images.
    `short` maps model names to the short labels printed under each image.
    """
    from PIL import Image

    n = len(batch.names)
    rows = int(np.ceil(n / cols))
    short = short or {m: m for m in preds}
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.6), squeeze=False,
                             gridspec_kw={"hspace": 0.75})
    for ax in axes.flat:
        ax.axis("off")
    for i in range(n):
        ax = axes.flat[i]
        with Image.open(batch.paths[i]) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = min(w, h)                      # show the same square crop the models see
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
            im.thumbnail((160, 160))
            ax.imshow(np.asarray(im))
        ax.set_title(batch.names[i].rsplit(".", 1)[0], fontsize=7)
        for j, (m, p) in enumerate(preds.items()):
            color = "black" if batch.labels[i] < 0 else \
                ("tab:green" if p[i] == batch.labels[i] else "tab:red")
            ax.text(0.5, -0.04 - 0.11 * j, f"{short[m]}: {classes[p[i]]}", color=color,
                    fontsize=7, ha="center", va="top", transform=ax.transAxes)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.07, wspace=0.08)
    return fig


def plot_nearest_neighbors(test_raw, y_test, train_raw, y_train, neighbor_idx, classes):
    """Each row: a test image, then its nearest training images by distance.

    The nearest one gets a green frame if its label matches, red otherwise.
    """
    n, k = neighbor_idx.shape
    fig, axes = plt.subplots(n, k + 1, figsize=((k + 1) * 1.05, n * 1.15), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(test_raw[i])
        axes[i, 0].set_title(f"test: {classes[y_test[i]]}", fontsize=7)
        for j in range(k):
            ax = axes[i, j + 1]
            t = neighbor_idx[i, j]
            ax.imshow(train_raw[t])
            ax.set_title(classes[y_train[t]], fontsize=6)
            if j == 0:
                color = "tab:green" if y_train[t] == y_test[i] else "tab:red"
                for side in ax.spines.values():
                    side.set_edgecolor(color); side.set_linewidth(3)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_channel_histograms(X_raw, X_norm, max_pixels: int = 2_000_000, seed: int = 0):
    """Per-channel pixel histograms before and after normalization."""
    rng = np.random.default_rng(seed)
    raw = X_raw.reshape(-1, 3)
    norm = X_norm.reshape(-1, 3)
    if len(raw) > max_pixels:
        idx = rng.choice(len(raw), max_pixels, replace=False)
        raw, norm = raw[idx], norm[idx]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for c, color in enumerate(("tab:red", "tab:green", "tab:blue")):
        axes[0].hist(raw[:, c], bins=64, alpha=0.5, color=color, label="RGB"[c])
        axes[1].hist(norm[:, c], bins=64, alpha=0.5, color=color, label="RGB"[c])
    axes[0].set_title("raw uint8 [0, 255]")
    axes[1].set_title("normalized (zero mean, unit std)")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    return fig
