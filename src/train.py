"""Training / evaluation loop for the PyTorch classifiers (Phase 4).

Design choices (justified in the report):
* SGD + Nesterov momentum with a OneCycle learning-rate schedule: warm-up then
  cosine decay; converges in few epochs and generalizes well on CIFAR-10.
* Weight decay (L2 regularization) on conv/linear weights only, not on
  BatchNorm parameters or biases.
* Mixed precision (float16 autocast) on CUDA GPUs for speed; disabled on CPU,
  so results there are plain float32.
* The checkpoint with the best *validation* accuracy is kept; the test set is
  only touched once, at the very end.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def _param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)   # biases/BN are 1-D
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, return_outputs: bool = False):
    """Mean cross-entropy and accuracy on a loader (optionally the raw logits)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    all_logits, all_y = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x).float()
        total_loss += loss_fn(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
        if return_outputs:
            all_logits.append(logits.cpu())
            all_y.append(y.cpu())
    out = {"loss": total_loss / n, "acc": correct / n}
    if return_outputs:
        out["logits"] = torch.cat(all_logits).numpy()
        out["y"] = torch.cat(all_y).numpy()
    return out


def fit(model: nn.Module, loaders: dict, device, epochs: int = 30, lr: float = 0.1,
        weight_decay: float = 5e-4, momentum: float = 0.9,
        ckpt_path: str | Path | None = None, max_train_batches: int | None = None,
        verbose: bool = True) -> dict:
    """Train with SGD + OneCycle; keep and reload the best-validation weights.

    `max_train_batches` limits each epoch (for quick smoke tests on CPU).
    Returns a history dict with per-epoch train/val loss and accuracy.
    """
    model.to(device)
    use_amp = device.type == "cuda"
    opt = torch.optim.SGD(_param_groups(model, weight_decay), lr=lr,
                          momentum=momentum, nesterov=True)
    steps = len(loaders["train"]) if max_train_batches is None else \
        min(max_train_batches, len(loaders["train"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=steps, pct_start=0.25)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "time")}
    best_acc, best_state = -1.0, None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for b, (x, y) in enumerate(loaders["train"]):
            if b >= steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            run_n += len(y)

        val = evaluate(model, loaders["val"], device)
        hist["train_loss"].append(run_loss / run_n)
        hist["train_acc"].append(run_correct / run_n)
        hist["val_loss"].append(val["loss"])
        hist["val_acc"].append(val["acc"])
        hist["lr"].append(sched.get_last_lr()[0])
        hist["time"].append(time.perf_counter() - t0)
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"epoch {ep:>3}/{epochs}  train loss {hist['train_loss'][-1]:.4f} "
                  f"acc {hist['train_acc'][-1]:.4f} | val loss {val['loss']:.4f} "
                  f"acc {val['acc']:.4f} | {hist['time'][-1]:.1f}s")

    model.load_state_dict(best_state)
    hist["best_val_acc"] = best_acc
    hist["total_time"] = time.perf_counter() - t_start
    if ckpt_path is not None:
        save_checkpoint(model, hist, ckpt_path)
    return hist


def save_checkpoint(model: nn.Module, history: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "history": history}, path)


def load_checkpoint(model: nn.Module, path: str | Path, device="cpu") -> dict:
    """Load weights into `model`; returns the saved training history."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return ckpt["history"]


@torch.no_grad()
def predict_logits(model: nn.Module, X_nchw: np.ndarray, device,
                   batch_size: int = 512) -> np.ndarray:
    """Raw scores for a normalized NCHW NumPy array (e.g. internet images)."""
    model.eval()
    out = []
    for s in range(0, len(X_nchw), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(X_nchw[s:s + batch_size])).to(device)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy() if out else np.empty((0, 10), np.float32)
