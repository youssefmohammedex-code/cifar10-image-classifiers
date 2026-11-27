"""Multiclass SVM (hinge) loss and softmax cross-entropy loss: forward pass only.

Both functions take a score matrix and integer targets and return the loss
value. As required, no gradients are computed and no weights are optimized.

    scores : (N, C) float array, scores[i, j] = score of class j for sample i
    y      : (N,)  int array, correct class index of each sample

Notation used in the report: s_ij = scores[i, j], y_i = y[i].
"""
from __future__ import annotations

import numpy as np


def _check(scores: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if scores.ndim != 2 or y.shape != (scores.shape[0],):
        raise ValueError(f"expected scores (N, C) and y (N,), got {scores.shape}, {y.shape}")
    if y.min() < 0 or y.max() >= scores.shape[1]:
        raise ValueError("targets must be in [0, C)")
    return scores, y


def _reduce(per_sample: np.ndarray, reduction: str):
    if reduction == "mean":
        return float(per_sample.mean())
    if reduction == "sum":
        return float(per_sample.sum())
    if reduction == "none":
        return per_sample
    raise ValueError(f"unknown reduction '{reduction}'")


def svm_loss(scores, y, delta: float = 1.0, reduction: str = "mean"):
    """Multiclass SVM hinge loss (Weston-Watkins / CS231n form).

        L_i = sum_{j != y_i} max(0, s_ij - s_{i,y_i} + delta)
        L   = (1/N) sum_i L_i

    The loss is zero for a sample once the correct score beats every other
    score by at least `delta`.
    """
    scores, y = _check(scores, y)
    rows = np.arange(scores.shape[0])
    correct = scores[rows, y][:, None]                         # (N, 1)
    margins = np.maximum(0.0, scores - correct + delta)       # (N, C)
    margins[rows, y] = 0.0           # j == y_i would always contribute delta
    return _reduce(margins.sum(axis=1), reduction)


def log_softmax(scores) -> np.ndarray:
    """Numerically stable log-softmax along the class axis.

    Subtracting the row max does not change softmax (it cancels between the
    numerator and denominator) but keeps exp() from overflowing: the largest
    exponent becomes exp(0) = 1, so the normalizer is 1 + r with
    r = sum of exp(s_j - max) over the *other* classes.

    log(1 + r) is computed with log1p: for a confident prediction r can be
    ~1e-48, and 1 + r rounds to exactly 1.0 in float64, so a plain log would
    report a loss of 0 instead of ~1e-48.
    """
    scores = np.asarray(scores, dtype=np.float64)
    rows = np.arange(scores.shape[0])
    top = scores.argmax(axis=1)
    shifted = scores - scores[rows, top][:, None]
    e = np.exp(shifted)
    e[rows, top] = 0.0                                   # leave out the max term (exp(0) = 1)
    return shifted - np.log1p(e.sum(axis=1, keepdims=True))


def softmax(scores) -> np.ndarray:
    """Class probabilities; each row sums to 1."""
    return np.exp(log_softmax(scores))


def cross_entropy_loss(scores, y, reduction: str = "mean"):
    """Softmax cross-entropy loss.

        p_ij = exp(s_ij) / sum_k exp(s_ik)
        L_i  = -log p_{i,y_i} = -s_{i,y_i} + log sum_k exp(s_ik)
        L    = (1/N) sum_i L_i
    """
    scores, y = _check(scores, y)
    logp = log_softmax(scores)
    return _reduce(-logp[np.arange(scores.shape[0]), y], reduction)
