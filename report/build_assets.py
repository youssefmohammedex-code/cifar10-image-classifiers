"""Regenerate every figure and number used in report.tex.

Run from anywhere:   python report/build_assets.py

Writes
  report/figures/*.pdf, *.png      figures
  report/generated/results.tex     \\newcommand macros with every number quoted in the text
  report/generated/*_table.tex     table bodies

Re-run it after training the CNN on Colab (checkpoints/cnn.pt) and the report
updates itself; while only the quick CPU checkpoint exists, the report prints a
warning next to every CNN result.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import data as D, preprocess as pp, knn as K, losses as Lo, models as M
from src import train as T, inference as I, utils as U

FIG = ROOT / "report" / "figures"
GEN = ROOT / "report" / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
SEED = 0
macros: dict[str, str] = {}


def mac(name: str, value) -> None:
    assert name.isalpha(), name          # LaTeX macro names: letters only
    macros[name] = str(value)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def sci(x: float) -> str:
    """LaTeX scientific notation, e.g. 3.4\\times 10^{-48}."""
    if x == 0:
        return "$0$"
    if 1e-2 <= abs(x) < 1e3:
        return f"${x:.2f}$"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times 10^{{{int(e)}}}$"


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, bbox_inches="tight", dpi=220 if name.endswith(".png") else None)
    plt.close(fig)
    print("  figure", name)


def write_table(name: str, colspec: str, header: str, rows: list[str]) -> None:
    """Write a complete tabular (safer than \\input-ing rows inside a tabular)."""
    body = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule",
            *rows, "\\bottomrule", "\\end{tabular}"]
    (GEN / name).write_text("\n".join(body) + "\n", encoding="utf-8")
    print("  table ", name)


U.set_seed(SEED)
device = U.get_device()

# ---------------------------------------------------------------- Phase 1
print("Phase 1")
data = D.prepare_cifar10(seed=SEED)
for c, ch in zip("RGB", range(3)):
    mac(f"mean{c}", f"{data.stats['mean'][ch]:.4f}")
    mac(f"std{c}", f"{data.stats['std'][ch]:.4f}")
save(U.show_class_samples(data.X_train_raw, data.y_train, D.CLASSES, per_class=10), "samples.png")
save(U.plot_channel_histograms(data.X_train_raw, data.X_train), "histograms.pdf")

# ---------------------------------------------------------------- Phase 2
print("Phase 2")
Xtr, ytr, Xte, yte, tr_idx, te_idx = D.knn_subset(data, 5000, 500, seed=SEED, return_indices=True)
clf = K.KNearestNeighbor().train(Xtr, ytr)
t0 = time.perf_counter(); dists = clf.compute_distances(Xte); t_vec = time.perf_counter() - t0


# Naive baselines, used only to verify and time the vectorized classifier.
def distances_two_loops(X, Xtr):
    d = np.zeros((len(X), len(Xtr)), dtype=np.float32)
    for i in range(len(X)):
        for j in range(len(Xtr)):
            d[i, j] = np.sqrt(np.sum((X[i] - Xtr[j]) ** 2))
    return d


def distances_one_loop(X, Xtr):
    d = np.zeros((len(X), len(Xtr)), dtype=np.float32)
    for i in range(len(X)):
        d[i] = np.sqrt(np.sum((Xtr - X[i]) ** 2, axis=1))
    return d


t0 = time.perf_counter(); d1 = distances_one_loop(Xte[:20], Xtr); t_one = (time.perf_counter() - t0) * 25
t0 = time.perf_counter(); d2 = distances_two_loops(Xte[:4], Xtr); t_two = (time.perf_counter() - t0) * 125
mac("tVec", f"{t_vec:.2f}"); mac("tOne", f"{t_one:.0f}"); mac("tTwo", f"{t_two:.0f}")
mac("speedOne", f"{t_one / t_vec:.0f}"); mac("speedTwo", f"{t_two / t_vec:.0f}")
err = max(np.abs(dists[:20] - d1).max(), np.abs(dists[:4] - d2).max())
mant, ex = f"{err:.1e}".split("e")
mac("distErr", f"${mant}\\times 10^{{{int(ex)}}}$")
save(U.plot_distance_matrix(dists, yte, ytr), "distance_matrix.png")

k_choices = [1, 3, 5, 8, 10, 12, 15, 20, 50, 100]
cv = K.cross_validate_k(Xtr, ytr, k_choices, seed=SEED)
cv_low = K.cross_validate_k(Xtr, ytr, k_choices, seed=SEED, tie_break="lowest_label")
best_k, best_k_low = K.best_k(cv), K.best_k(cv_low)
mac("bestK", best_k); mac("bestKLow", best_k_low)
mac("cvBest", pct(cv[best_k].mean())); mac("cvBestStd", pct(cv[best_k].std()))
write_table("cv_table.tex", "@{}rcc@{}", "$k$ & lowest label & nearest (mean $\\pm$ std)", [
    f"{k} & {pct(cv_low[k].mean())} & {pct(cv[k].mean())} $\\pm$ {pct(cv[k].std())} \\\\"
    for k in k_choices])
fig = U.plot_cv_results(cv)
save(fig, "cv.pdf")

pred500 = clf.predict(Xte, k=best_k)
mac("knnTestAcc", pct(np.mean(pred500 == yte)))
mac("knnTestAccLow", pct(np.mean(clf.predict(Xte, k=best_k_low, tie_break="lowest_label") == yte)))
save(U.plot_confusion_matrix(yte, pred500, D.CLASSES, title=f"k-NN (k={best_k}), 500 test images"),
     "confusion_knn.pdf")

# --- course questions on k-NN (Lecture 2 / Tutorial 2)
nn_idx = clf.nearest_indices(dists[:8], 6)
save(U.plot_nearest_neighbors(data.X_test_raw[te_idx[:8]], yte[:8], data.X_train_raw[tr_idx], ytr,
                              nn_idx, D.CLASSES), "nearest_neighbors.png")
mac("nnFirstCorrect", pct(np.mean(ytr[clf.nearest_indices(dists, 1)[:, 0]] == yte)))
# Tuning on the training data itself: every image is its own nearest neighbour
self_pred = clf.predict(Xtr[:1000], k=1)
mac("selfAcc", pct(np.mean(self_pred == ytr[:1000])))
# How often does the vote tie, for each k? (top count shared by 2+ classes)
for k_tie, name in [(2, "Two"), (3, "Three"), (4, "Four"), (5, "Five")]:
    counts = clf.vote_counts(clf.nearest_indices(dists, k_tie))
    top = counts.max(axis=1, keepdims=True)
    mac(f"tie{name}", pct(np.mean((counts == top).sum(axis=1) > 1)))
cv_std = np.array([cv[k].std() for k in k_choices])
mac("cvStdMin", pct(cv_std.min())); mac("cvStdMax", pct(cv_std.max()))
fold_acc = cv[best_k]
mac("foldMin", pct(fold_acc.min())); mac("foldMax", pct(fold_acc.max()))

# ---------------------------------------------------------------- Phase 3
print("Phase 3")
S = np.array([[3.2, 5.1, -1.7], [1.3, 4.9, 2.0], [2.2, 2.5, -3.1]]); Y = np.array([0, 1, 2])
for name, v in zip("ABC", Lo.svm_loss(S, Y, reduction="none")):
    mac(f"svm{name}", f"{v:.1f}")
for name, v in zip("ABC", Lo.cross_entropy_loss(S, Y, reduction="none")):
    mac(f"ce{name}", f"{v:.2f}")
mac("svmMean", f"{Lo.svm_loss(S, Y):.2f}"); mac("ceMean", f"{Lo.cross_entropy_loss(S, Y):.2f}")
rng = np.random.default_rng(SEED)
s0 = rng.normal(scale=1e-4, size=(1000, 10)); y0 = rng.integers(0, 10, 1000)
mac("ceInit", f"{Lo.cross_entropy_loss(s0, y0):.4f}"); mac("svmInit", f"{Lo.svm_loss(s0, y0):.4f}")

# --- course questions on the losses (Lecture 2 / Tutorial 2), answered with our code
C = S.shape[1]
incl = np.maximum(0, S - S[np.arange(3), Y][:, None] + 1).sum(axis=1)     # sum also over j = y_i
for name, v in zip("ABC", incl):
    mac(f"svmIncl{name}", f"{v:.1f}")
mac("svmInclMean", f"{incl.mean():.2f}")
per = Lo.svm_loss(S, Y, reduction="none") / (C - 1)                       # mean instead of sum
for name, v in zip("ABC", per):
    mac(f"svmAvg{name}", f"{v:.2f}")
mac("svmAvgMean", f"{per.mean():.2f}")
mac("svmCarNudge", f"{Lo.svm_loss(S[[1]] + np.array([[0.3, -0.2, 0.4]]), Y[[1]]):.1f}")
mac("svmCarTwoW", f"{Lo.svm_loss(2 * S[[1]], Y[[1]]):.1f}")
P3 = np.array([[10, -2, 3], [10, 9, 9], [10, -100, -100]], dtype=float); y3 = np.zeros(3, int)
for name, v in zip("ABC", Lo.cross_entropy_loss(P3, y3, reduction="none")):
    mac(f"cePt{name}", sci(v))
mac("svmPtMax", f"{Lo.svm_loss(P3, y3, reduction='none').max():.1f}")
mac("cePtChanged", sci(Lo.cross_entropy_loss(np.array([[10., -90, -100]]), [0])))
mac("svmPtChanged", f"{Lo.svm_loss(np.array([[10., -90, -100]]), [0]):.1f}")
P3d = P3.copy(); P3d[:, 0] = 20
for name, v in zip("ABC", Lo.cross_entropy_loss(P3d, y3, reduction="none")):
    mac(f"ceDbl{name}", sci(v))
mac("svmDblMax", f"{Lo.svm_loss(P3d, y3, reduction='none').max():.1f}")

# ---------------------------------------------------------------- Phase 4
print("Phase 4")
nets, hists = {}, {}
cnn_full = Path("checkpoints/cnn.pt").exists()
for name, ck in [("MLP", "checkpoints/mlp.pt"),
                 ("CNN", "checkpoints/cnn.pt" if cnn_full else "checkpoints/cnn_quick.pt")]:
    m = M.build_model(name.lower())
    hists[name] = T.load_checkpoint(m, ck, device)
    nets[name] = m
    mac(f"params{name.lower().capitalize()}", f"{M.count_parameters(m) / 1e6:.2f}")
    mac(f"epochs{name.lower().capitalize()}", len(hists[name]["train_loss"]))
    mac(f"trainMin{name.lower().capitalize()}", f"{hists[name]['total_time'] / 60:.1f}")
    mac(f"bestVal{name.lower().capitalize()}", pct(hists[name]["best_val_acc"]))
mac("cnnNote", "" if cnn_full else
    r"\textbf{[Preliminary: CNN trained only briefly on CPU; re-run after Colab training.]} ")
mac("cnnTableNote", "" if cnn_full else r"\\[3pt] \small $^*$ \cnnNote")
mac("cnnDevice", "a GPU on Google Colab" if cnn_full else "CPU (short pipeline check)")
mac("finalTrainCnn", pct(hists["CNN"]["train_acc"][-1]))
mac("finalValCnn", pct(hists["CNN"]["val_acc"][-1]))
mac("finalTrainMlp", pct(hists["MLP"]["train_acc"][-1]))
mac("finalValMlp", pct(hists["MLP"]["val_acc"][-1]))
save(U.plot_history(hists), "history.pdf")

test_loader = torch.utils.data.DataLoader(D.CIFARTensorDataset(data.X_test, data.y_test),
                                          batch_size=512)   # test only: no 550 MB train copy
res = {n: T.evaluate(m, test_loader, device, return_outputs=True) for n, m in nets.items()}
for n in nets:
    save(U.plot_confusion_matrix(res[n]["y"], res[n]["logits"].argmax(1), D.CLASSES,
                                 title=f"{n}, full test set"), f"confusion_{n.lower()}.pdf")
    mac(f"ourCE{n.lower().capitalize()}", f"{Lo.cross_entropy_loss(res[n]['logits'], res[n]['y']):.4f}")
    mac(f"torchCE{n.lower().capitalize()}", f"{res[n]['loss']:.4f}")
    mac(f"ourSVM{n.lower().capitalize()}", f"{Lo.svm_loss(res[n]['logits'], res[n]['y']):.3f}")

X_test_flat = pp.to_knn(data.X_test)
X_train_flat = pp.to_knn(data.X_train)
t0 = time.perf_counter(); knn_full = K.KNearestNeighbor().train(X_train_flat, data.y_train)
mac("tTrainKnn", f"{(time.perf_counter() - t0) * 1e3:.2f}")       # milliseconds
rows, accs10k = [], {}
t0 = time.perf_counter(); p = clf.predict(X_test_flat, k=best_k); t = time.perf_counter() - t0
accs10k["knn5k"] = np.mean(p == data.y_test)
rows.append(f"$k$-NN, $k{{=}}{best_k}$, 5k train & {pct(np.mean(p[te_idx] == yte))} & {pct(accs10k['knn5k'])} "
            f"& {t:.1f} & {Xtr.nbytes / 2**20:.0f} & -- \\\\")
t0 = time.perf_counter(); p_full = knn_full.predict(X_test_flat, k=best_k); t = time.perf_counter() - t0
accs10k["knn45k"] = np.mean(p_full == data.y_test)
rows.append(f"$k$-NN, $k{{=}}{best_k}$, 45k train & {pct(np.mean(p_full[te_idx] == yte))} & {pct(accs10k['knn45k'])} "
            f"& {t:.1f} & {knn_full.X_train.nbytes / 2**20:.0f} & -- \\\\")
for n, m in nets.items():
    t0 = time.perf_counter(); lg = T.predict_logits(m, pp.to_nchw(data.X_test), device); t = time.perf_counter() - t0
    accs10k[n] = np.mean(lg.argmax(1) == data.y_test)
    star = "$^*$" if (n == "CNN" and not cnn_full) else ""
    rows.append(f"{n}{star} & {pct(np.mean(lg.argmax(1)[te_idx] == yte))} & {pct(accs10k[n])} & {t:.1f} "
                f"& {M.count_parameters(m) * 4 / 2**20:.1f} & {hists[n]['total_time'] / 60:.1f} min \\\\")
write_table("comparison_table.tex", "@{}lccccc@{}",
            "Model & acc.\\ (500) & acc.\\ (10k) & predict (s) & stored (MB) & training", rows)
mac("knnFullAcc", pct(accs10k["knn45k"])); mac("knnSubAcc", pct(accs10k["knn5k"]))
mac("mlpAcc", pct(accs10k["MLP"])); mac("cnnAcc", pct(accs10k["CNN"]))

knn_proba = clf.predict_proba(Xte, k=best_k)
cnn_proba = Lo.softmax(T.predict_logits(nets["CNN"], pp.to_nchw(data.X_test[te_idx]), device))
save(U.plot_score_comparison(data.X_test_raw[te_idx], yte, knn_proba, cnn_proba, D.CLASSES, n=5),
     "scores.pdf")
true_votes = knn_proba[np.arange(len(yte)), yte]
mac("zeroVote", pct(np.mean(true_votes == 0)))
mac("knnDistinct", len(np.unique(knn_proba.round(6))))
mac("cnnDistinct", len(np.unique(cnn_proba.round(6))))
for n, P in [("Knn", knn_proba), ("Cnn", cnn_proba)]:
    ok = P.argmax(1) == yte
    mac(f"top{n}Right", f"{P.max(1)[ok].mean():.2f}"); mac(f"top{n}Wrong", f"{P.max(1)[~ok].mean():.2f}")

# ---------------------------------------------------------------- Phase 5
print("Phase 5")
web = I.load_folder("custom_images", D.CLASSES)
stats_disk = pp.load_norm_stats(D.STATS_PATH)
scores, preds = I.predict_all(web, stats_disk, knn=knn_full, k=best_k, nets=nets, device=device)
acc = I.accuracy_table(web, preds)
known = web.labels >= 0
mac("webN", len(web.names)); mac("webKnown", int(known.sum())); mac("webOther", int((~known).sum()))
test_ref = {f"k-NN (k={best_k})": accs10k["knn45k"], "MLP": accs10k["MLP"], "CNN": accs10k["CNN"]}
label = {f"k-NN (k={best_k})": f"$k$-NN ($k{{=}}{best_k}$, 45k train)", "MLP": "MLP",
         "CNN": "CNN" + ("" if cnn_full else "$^*$")}
rows = []
for n, a in acc.items():
    P = scores[n]
    rows.append(f"{label[n]} & {int(round(a * known.sum()))}/{int(known.sum())} ({pct(a)}) & "
                f"{pct(test_ref[n])} & {P[known].max(1).mean():.2f} & {P[~known].max(1).mean():.2f} \\\\")
write_table("internet_table.tex", "@{}lcccc@{}",
            "Model & internet & CIFAR-10 test & top score (labeled) & top score (other)", rows)
mac("webKnnAcc", pct(acc[f"k-NN (k={best_k})"])); mac("webMlpAcc", pct(acc["MLP"]))
mac("webCnnAcc", pct(acc["CNN"]))
save(U.plot_internet_compact(web, preds, D.CLASSES,
                             short={f"k-NN (k={best_k})": "k-NN", "MLP": "MLP", "CNN": "CNN"}),
     "internet.png")

# ---------------------------------------------------------------- write macros
lines = ["% Generated by report/build_assets.py -- do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(GEN / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(macros)} macros to report/generated/results.tex")
