"""Lightweight Dual-Stream CNN and temperature-scaled gating for BBBC048.

Architectures:
  - SingleStreamCycleNet: 3-block CNN encoder (BF-only or DF-only ablation).
  - DualStreamCycleNet: separate lightweight CNN encoders for Ch3 (brightfield)
    and Ch6 (darkfield/SSC) with feature concatenation and fusion head.
    Ch4 (DNA fluorescence stain) is NEVER used.

Reliability & Efficiency:
  - Tempered inverse-frequency class weights in CrossEntropyLoss.
  - Rotation/flip data augmentation (physically valid for flow-cytometry cells).
  - Post-hoc Temperature Scaling fit strictly on the validation set.
  - Dynamic confidence-gated routing (Strategy D: calibrated BF-only -> Dual-Stream)
    compared against matched-budget random routing (Strategy E).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class CellCycleDataset(Dataset):
    """In-memory paired (Ch3 BF, Ch6 DF) dataset for fast CPU training."""

    def __init__(
        self,
        bf_images: np.ndarray,
        df_images: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.bf = bf_images.astype(np.float32)
        self.df = df_images.astype(np.float32)
        self.y = labels.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bf = self.bf[idx].copy()
        df = self.df[idx].copy()

        if self.augment:
            # Apply identical spatial transforms to paired channels
            k = int(self.rng.integers(0, 4))
            if k > 0:
                bf = np.rot90(bf, k=k).copy()
                df = np.rot90(df, k=k).copy()
            if self.rng.random() < 0.5:
                bf = np.fliplr(bf).copy()
                df = np.fliplr(df).copy()
            if self.rng.random() < 0.5:
                bf = np.flipud(bf).copy()
                df = np.flipud(df).copy()

        bf_t = torch.from_numpy(bf).unsqueeze(0)
        df_t = torch.from_numpy(df).unsqueeze(0)
        y_t = torch.tensor(self.y[idx], dtype=torch.long)
        return bf_t, df_t, y_t


class ConvEncoder(nn.Module):
    """Compact 3-block CNN encoder outputting a 64-D optical representation."""

    def __init__(self, in_channels: int = 1, feat_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(32, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class SingleStreamCycleNet(nn.Module):
    """Single-channel CNN classifier (Strategy A: BF-only, Strategy B: DF-only)."""

    def __init__(self, n_classes: int = 7, feat_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = ConvEncoder(1, feat_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class DualStreamCycleNet(nn.Module):
    """Dual-stream CNN fusing brightfield (Ch3) and darkfield (Ch6) embeddings."""

    def __init__(self, n_classes: int = 7, feat_dim: int = 64, dropout: float = 0.30) -> None:
        super().__init__()
        self.bf_encoder = ConvEncoder(1, feat_dim)
        self.df_encoder = ConvEncoder(1, feat_dim)
        self.fusion = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, n_classes),
        )

    def forward(self, x_bf: torch.Tensor, x_df: torch.Tensor) -> torch.Tensor:
        z_bf = self.bf_encoder(x_bf)
        z_df = self.df_encoder(x_df)
        return self.fusion(torch.cat([z_bf, z_df], dim=1))


def compute_tempered_class_weights(y_train: np.ndarray, n_classes: int = 7, power: float = 0.5) -> torch.Tensor:
    """Tempered inverse-frequency weights w_c ~ (N / count_c)^power, normalized to mean 1."""
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = (counts.sum() / counts) ** power
    norm = raw / raw.mean()
    return torch.tensor(norm, dtype=torch.float32)


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits_t = torch.tensor(logits_val, dtype=torch.float32)
    y_t = torch.tensor(y_val, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    scaled -= scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    return e / e.sum(axis=1, keepdims=True)
