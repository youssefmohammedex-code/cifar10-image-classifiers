"""k-Nearest Neighbor classifier implemented from scratch with NumPy.

The production path is fully vectorized:

    ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y

so the whole (num_test, num_train) distance matrix comes from a single matrix
product plus two broadcast row/column norms, with no Python loops. Voting is
vectorized as well (one-hot labels summed over neighbors).

The only Python loops in this module iterate over *batches* of test images
(`predict`, to bound memory) and over *folds and k values* (cross-validation);
none of them touches individual pixels or image pairs. Naive loop-based
distance functions, used only as a speed/correctness baseline, live in the
demo notebook and the report script, not in the classifier.
"""
from __future__ import annotations

import numpy as np


class KNearestNeighbor:
    """k-NN with L2 distance and majority vote."""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    # ------------------------------------------------------------------ train
    def train(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbor":
        """k-NN "training" is just memorizing the data: O(1) time, O(N*D) memory."""
        self.X_train = np.asarray(X, dtype=np.float32)
        self.y_train = np.asarray(y, dtype=np.int64)
        return self

    # -------------------------------------------------------------- distances
    def compute_distances(self, X: np.ndarray) -> np.ndarray:
        """Vectorized L2 distances, shape (num_test, num_train). No loops."""
        X = np.asarray(X, dtype=np.float32)
        test_sq = np.sum(X ** 2, axis=1, keepdims=True)          # (M, 1)
        train_sq = np.sum(self.X_train ** 2, axis=1)              # (N,)
        cross = X @ self.X_train.T                                # (M, N)
        d2 = test_sq + train_sq - 2.0 * cross                     # broadcast -> (M, N)
        # Floating-point cancellation can give tiny negatives (e.g. -1e-4) for
        # near-identical vectors; clamp before the square root to avoid NaN.
        return np.sqrt(np.maximum(d2, 0.0))

    # ---------------------------------------------------------------- predict
    def nearest_indices(self, dists: np.ndarray, k: int) -> np.ndarray:
        """Indices of the k closest training points per row, sorted by distance.

        `argpartition` finds the k smallest in O(N) per row; only those k are
        then sorted, instead of sorting all N training distances.
        """
        k = min(k, dists.shape[1])
        if k < dists.shape[1]:
            part = np.argpartition(dists, k - 1, axis=1)[:, :k]
        else:
            part = np.tile(np.arange(dists.shape[1]), (dists.shape[0], 1))
        order = np.argsort(np.take_along_axis(dists, part, axis=1), axis=1)
        return np.take_along_axis(part, order, axis=1)

    def vote_counts(self, neighbor_idx: np.ndarray) -> np.ndarray:
        """(M, k) neighbor indices -> (M, C) vote counts, without loops."""
        labels = self.y_train[neighbor_idx]                      # (M, k)
        # One-hot each neighbor's label and sum over the k neighbors.
        return np.eye(self.num_classes, dtype=np.int64)[labels].sum(axis=1)

    def vote(self, neighbor_idx: np.ndarray, tie_break: str = "nearest") -> np.ndarray:
        """Majority vote over sorted neighbors -> predicted labels (M,).

        tie_break="lowest_label": ties go to the smallest class index
            (np.argmax returns the first maximum), the CS231n convention.
        tie_break="nearest": among the tied classes, the one that owns the
            single closest neighbor wins. Implemented exactly with integers:
                score_c = count_c * (k + 1) - first_rank_c
            where first_rank_c in [0, k] is the rank of class c's closest
            neighbor (k if c got no vote). Since first_rank_c <= k < k + 1, a
            higher count always wins; the rank only decides equal counts.
        """
        counts = self.vote_counts(neighbor_idx)                      # (M, C)
        if tie_break == "nearest":
            k = neighbor_idx.shape[1]
            onehot = np.eye(self.num_classes, dtype=bool)[self.y_train[neighbor_idx]]  # (M, k, C)
            first_rank = np.where(onehot.any(axis=1), onehot.argmax(axis=1), k)        # (M, C)
            counts = counts * (k + 1) - first_rank
        elif tie_break != "lowest_label":
            raise ValueError(f"unknown tie_break '{tie_break}'")
        return counts.argmax(axis=1)

    def predict_labels(self, dists: np.ndarray, k: int = 1,
                       tie_break: str = "nearest") -> np.ndarray:
        """Majority vote among the k nearest neighbors (see `vote` for ties)."""
        return self.vote(self.nearest_indices(dists, k), tie_break)

    def predict_proba(self, X: np.ndarray, k: int = 1) -> np.ndarray:
        """Vote fractions per class: k-NN's analogue of softmax probabilities."""
        idx = self.nearest_indices(self.compute_distances(X), k)
        return self.vote_counts(idx) / idx.shape[1]

    def predict(self, X: np.ndarray, k: int = 1, batch_size: int = 1000,
                tie_break: str = "nearest") -> np.ndarray:
        """Predict in test batches so the distance matrix never gets too large."""
        X = np.asarray(X, dtype=np.float32)
        return np.concatenate([
            self.predict_labels(self.compute_distances(X[s:s + batch_size]), k, tie_break)
            for s in range(0, len(X), batch_size)
        ])


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def cross_validate_k(X: np.ndarray, y: np.ndarray, k_choices, num_folds: int = 5,
                     num_classes: int = 10, seed: int = 0,
                     tie_break: str = "nearest") -> dict[int, np.ndarray]:
    """Return {k: accuracy on each of the `num_folds` held-out folds}.

    The distance matrix for each fold is computed once and the neighbors are
    sorted once up to max(k); every k then reuses those sorted neighbors, so
    trying 10 values of k costs about the same as trying one.
    """
    k_choices = sorted(k_choices)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    folds = np.array_split(perm, num_folds)
    results = {k: np.zeros(num_folds) for k in k_choices}

    for f in range(num_folds):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(num_folds) if j != f])
        clf = KNearestNeighbor(num_classes).train(X[tr_idx], y[tr_idx])
        dists = clf.compute_distances(X[val_idx])
        nearest = clf.nearest_indices(dists, max(k_choices))   # sorted by distance
        for k in k_choices:
            pred = clf.vote(nearest[:, :k], tie_break)
            results[k][f] = np.mean(pred == y[val_idx])
    return results


def best_k(results: dict[int, np.ndarray]) -> int:
    """k with the highest mean CV accuracy (ties go to the smaller, simpler k)."""
    return max(results, key=lambda k: (results[k].mean(), -k))
