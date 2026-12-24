"""Benchmark Shared-Backbone Early-Exit Dual-Stream CNN wall-clock latency.

Solves the unshared-encoder latency overhead identified in earlier Strategy D runs:
  - Computes z_bf = bf_encoder(x_bf) ONCE for every cell.
  - Only escalated cells execute df_encoder(x_df) + fusion([z_bf, z_df]).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cnn import ConvEncoder, DualStreamCycleNet, SingleStreamCycleNet  # noqa: E402

TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"


class SharedStemDualStreamNet(nn.Module):
    """Dual-Stream CNN with a shared brightfield early-exit head."""

    def __init__(self, n_classes: int = 7, feat_dim: int = 64) -> None:
        super().__init__()
        self.bf_encoder = ConvEncoder(1, feat_dim)
        self.bf_head = nn.Linear(feat_dim, n_classes)
        self.df_encoder = ConvEncoder(1, feat_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    @torch.no_grad()
    def forward_early_exit(
        self,
        x_bf: torch.Tensor,
        x_df: torch.Tensor,
        escalate_mask: torch.Tensor,
    ) -> torch.Tensor:
        z_bf = self.bf_encoder(x_bf)
        logits = self.bf_head(z_bf)
        if escalate_mask.any():
            z_df = self.df_encoder(x_df[escalate_mask])
            fused = torch.cat([z_bf[escalate_mask], z_df], dim=1)
            logits = logits.clone()
            logits[escalate_mask] = self.fusion_head(fused)
        return logits


@torch.no_grad()
def time_fn(fn, n_cells: int, repeats: int = 5) -> tuple[float, float]:
    fn()  # warmup
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) / n_cells * 1000.0)
    return float(np.mean(times)), float(np.std(times, ddof=1))


def main() -> None:
    torch.manual_seed(42)
    n_cells = 1024
    x_bf = torch.randn(n_cells, 1, 64, 64)
    x_df = torch.randn(n_cells, 1, 64, 64)

    shared = SharedStemDualStreamNet().eval()
    unshared_bf = SingleStreamCycleNet().eval()
    unshared_both = DualStreamCycleNet().eval()

    rng = np.random.default_rng(42)
    masks = {
        0.25: torch.tensor(rng.random(n_cells) < 0.25, dtype=torch.bool),
        0.50: torch.tensor(rng.random(n_cells) < 0.50, dtype=torch.bool),
        0.75: torch.tensor(rng.random(n_cells) < 0.75, dtype=torch.bool),
    }

    configs = [
        ("BF-only (0%)", lambda: shared.bf_head(shared.bf_encoder(x_bf)), "#1f77b4"),
        ("Shared Gated (25%)", lambda: shared.forward_early_exit(x_bf, x_df, masks[0.25]), "#2ca02c"),
        ("Shared Gated (50%)", lambda: shared.forward_early_exit(x_bf, x_df, masks[0.50]), "#55a868"),
        ("Shared Gated (75%)", lambda: shared.forward_early_exit(x_bf, x_df, masks[0.75]), "#98df8a"),
        ("Always Both (100%)", lambda: unshared_both(x_bf, x_df), "#ff7f0e"),
        (
            "Unshared Gated (50%)",
            lambda: (unshared_bf(x_bf), unshared_both(x_bf[masks[0.50]], x_df[masks[0.50]])),
            "#d62728",
        ),
    ]

    rows = []
    for label, fn, color in configs:
        mean_ms, sd_ms = time_fn(fn, n_cells=n_cells, repeats=5)
        rows.append({"configuration": label, "ms_per_cell_mean": mean_ms, "ms_per_cell_sd": sd_ms, "color": color})

    df = pd.DataFrame(rows)
    df.drop(columns=["color"]).to_csv(TABLES_DIR / "shared_backbone_latency.csv", index=False)

    baseline_both = float(df.loc[df["configuration"] == "Always Both (100%)", "ms_per_cell_mean"].iloc[0])

    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=200)
    y = np.arange(len(df))
    ax.barh(y, df["ms_per_cell_mean"], xerr=df["ms_per_cell_sd"], color=df["color"], edgecolor="white", capsize=3)
    ax.axvline(baseline_both, color="#444444", linestyle="--", lw=1.0, alpha=0.7, label="Always Both baseline")
    ax.set_yticks(y)
    ax.set_yticklabels(df["configuration"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Measured CPU wall-clock latency (ms / cell, 5 repeats)")
    ax.set_title("Eliminating Gating Overhead: Shared-Backbone vs. Unshared Early-Exit CNN")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shared_backbone_latency.png")
    plt.close(fig)

    print("=== Shared-Backbone vs. Unshared Latency Benchmark (CPU, n=1,024 cells) ===")
    print(df.drop(columns=["color"]).to_string(index=False))


if __name__ == "__main__":
    main()
