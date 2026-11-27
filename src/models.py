"""Neural network classifiers for CIFAR-10 (Phase 4).

Two models are trained so the comparison with k-NN is fair in two ways:

* `MLP`  sees the same flattened 3072-pixel vectors as k-NN, so any accuracy
  gain comes from *learning* a function instead of memorizing examples.
* `CNN`  exploits the 2-D image structure (local filters shared across
  positions, pooling for translation tolerance), which is what really closes
  the gap to good accuracy.
"""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """3072 -> 1024 -> 512 -> 10, with BatchNorm, ReLU and dropout."""

    def __init__(self, in_dim: int = 3 * 32 * 32, hidden=(1024, 512),
                 num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        layers, d = [nn.Flatten()], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True),
                       nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)          # raw class scores (logits)


def conv_block(c_in: int, c_out: int, dropout: float) -> nn.Sequential:
    """[Conv3x3 -> BN -> ReLU] x 2 -> MaxPool 2x2 -> Dropout. Halves H and W."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(dropout),
    )


class CNN(nn.Module):
    """VGG-style network: 3 conv blocks (64-128-256) -> global avg pool -> linear.

    32x32 -> 16x16 -> 8x8 -> 4x4 feature maps. Conv layers use bias=False
    because the following BatchNorm has its own shift. Global average pooling
    replaces large fully-connected layers, keeping the model at ~1.15M weights.
    """

    def __init__(self, num_classes: int = 10, widths=(64, 128, 256),
                 dropouts=(0.1, 0.2, 0.3)):
        super().__init__()
        blocks, c = [], 3
        for w, p in zip(widths, dropouts):
            blocks.append(conv_block(c, w, p))
            c = w
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(c, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, **kwargs) -> nn.Module:
    return {"mlp": MLP, "cnn": CNN}[name.lower()](**kwargs)
