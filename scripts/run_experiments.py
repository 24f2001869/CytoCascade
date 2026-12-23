"""Extract paired BF/DF features from BBBC048 and run Strategies A-E.

Expects:
  - data/raw/Ground_truth.lst
  - extracted BBBC048 images under data/raw/ (preserving <Class>/<cell_id>_Ch*.ome.jpg)

Outputs:
  - data/processed/bbbc048_features.parquet (or .csv)
  - results/tables/strategy_summary.csv
  - results/tables/per_class_recall.csv
  - results/figures/class_distribution.png
  - results/figures/confusion_matrix_gated.png
  - results/figures/accuracy_cost_tradeoff.png
  - results/figures/rare_class_recall.png
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.features import extract_channel_features  # noqa: E402
from src.gating import run_five_strategy_comparison  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

CLASS_ORDER = ["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]


def parse_ground_truth(lst_path: Path) -> pd.DataFrame:
    """Parse Ground_truth.lst into one row per unique cell with aligned channel paths."""
    grouped: Dict[tuple[str, str], Dict[str, str]] = defaultdict(dict)
    for line in lst_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        rel = parts[2].strip().lstrip("./")
        cls_name = rel.split("/")[0]
        fname = rel.split("/")[-1]
        cell_id = fname.split("_")[0]
        channel = fname.split("_")[1].split(".")[0]  # Ch3, Ch4, Ch6
        grouped[(cls_name, cell_id)][channel] = rel

    rows = []
    for (cls_name, cell_id), ch_map in sorted(grouped.items()):
        if "Ch3" in ch_map and "Ch4" in ch_map and "Ch6" in ch_map:
            rows.append(
                {
                    "cell_uid": f"{cls_name}_{cell_id}",
                    "class": cls_name,
                    "cell_id": cell_id,
                    "ch3_rel": ch_map["Ch3"],  # Brightfield 1
                    "ch4_rel": ch_map["Ch4"],  # Brightfield 2
                    "ch6_rel": ch_map["Ch6"],  # Darkfield / SSC
                }
            )
    return pd.DataFrame(rows)


def resolve_image_root(sample_rel: str) -> Path:
    candidates = [
        RAW_DIR,
        RAW_DIR / "CellCycle" / "CellCycle",
    ] + [p for p in RAW_DIR.iterdir() if p.is_dir()]
    for root in candidates:
        if (root / sample_rel).exists():
            return root
    raise FileNotFoundError(
        f"Could not locate extracted BBBC048 image '{sample_rel}' under {RAW_DIR}."
    )


def plot_class_distribution(meta_df: pd.DataFrame) -> None:
    counts = meta_df["class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    bars = ax.bar(counts.index, counts.values, color="#3b6ea5", edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("Number of cells (log scale)")
    ax.set_title("BBBC048 Cell-Cycle Stage Distribution (32,266 cells)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:,}", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png")
    plt.close(fig)


def plot_tradeoff(summary_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    markers = {"logistic_regression": "o", "random_forest": "s"}
    colors = {
        "A_bf_only": "#1f77b4",
        "B_df_only": "#ff7f0e",
        "C_both_always": "#2ca02c",
        "D_confidence_gated": "#d62728",
        "E_random_matched_budget": "#9467bd",
    }
    for _, row in summary_df.iterrows():
        ax.scatter(
            row["escalation_rate"] * 100.0,
            row["macro_f1"],
            s=90,
            marker=markers.get(row["classifier"], "o"),
            color=colors.get(row["strategy"], "#444444"),
            edgecolors="white",
            linewidths=0.6,
            label=f"{row['classifier'][:2].upper()} · {row['strategy']}",
        )
    ax.set_xlabel("Darkfield channel escalation rate (%)")
    ax.set_ylabel("Macro-F1 score")
    ax.set_title("Accuracy vs. Optical-Channel Compute Budget (Strategies A–E)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.2, ncol=2, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_cost_tradeoff.png")
    plt.close(fig)


def plot_confusion(y_te: np.ndarray, y_pred: np.ndarray, labels: List[str], title: str) -> None:
    cm = confusion_matrix(y_te, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_gated.png")
    plt.close(fig)


def plot_rare_class_recall(per_class_df: pd.DataFrame, clf_name: str = "random_forest") -> None:
    sub = per_class_df[per_class_df["classifier"] == clf_name]
    strategies = ["A_bf_only", "B_df_only", "C_both_always", "D_confidence_gated", "E_random_matched_budget"]
    piv = sub.pivot(index="class", columns="strategy", values="recall").reindex(CLASS_ORDER)[strategies]

    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=200)
    x = np.arange(len(piv.index))
    w = 0.16
    for i, s in enumerate(strategies):
        ax.bar(x + (i - 2) * w, piv[s].to_numpy(), width=w, label=s)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-class recall")
    ax.set_title(f"Per-Class Recall Across Strategies ({clf_name})")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, ncol=3, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rare_class_recall.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=0, help="Optional cap per class for smoke tests (0=all).")
    parser.add_argument("--max-escalation", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    meta_df = parse_ground_truth(RAW_DIR / "Ground_truth.lst")
    plot_class_distribution(meta_df)

    if args.max_per_class > 0:
        meta_df = (
            meta_df.groupby("class", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), args.max_per_class), random_state=args.seed))
            .reset_index(drop=True)
        )

    img_root = resolve_image_root(meta_df["ch3_rel"].iloc[0])
    print(f"Resolved BBBC048 image root: {img_root}")
    print(f"Using Ch3 (brightfield) + Ch6 (darkfield/SSC); EXCLUDING Ch4 (DNA fluorescence stain) to prevent leakage.")
    print(f"Extracting features for {len(meta_df):,} cells...")

    bf_rows, df_rows, ids, labels = [], [], [], []
    bf_times, df_times = [], []

    for _, row in tqdm(meta_df.iterrows(), total=len(meta_df)):
        bf_img = cv2.imread(str(img_root / row["ch3_rel"]), cv2.IMREAD_UNCHANGED)
        df_img = cv2.imread(str(img_root / row["ch6_rel"]), cv2.IMREAD_UNCHANGED)
        if bf_img is None or df_img is None:
            continue
        bf_f, t_bf = extract_channel_features(bf_img, prefix="bf", polarity="auto")
        df_f, t_df = extract_channel_features(df_img, prefix="df", polarity="auto")
        bf_rows.append(bf_f)
        df_rows.append(df_f)
        bf_times.append(t_bf)
        df_times.append(t_df)
        ids.append(row["cell_uid"])
        labels.append(row["class"])

    X_bf = pd.DataFrame(bf_rows, index=ids)
    X_df = pd.DataFrame(df_rows, index=ids)
    y = np.asarray(labels)
    bf_feat_ms = float(np.mean(bf_times) * 1000.0)
    df_feat_ms = float(np.mean(df_times) * 1000.0)

    combined = pd.concat([X_bf, X_df], axis=1)
    combined.insert(0, "class", y)
    combined.to_csv(PROCESSED_DIR / "bbbc048_features.csv", index_label="cell_uid")

    idx_trval, idx_te = train_test_split(
        np.arange(len(y)), test_size=0.20, stratify=y, random_state=args.seed
    )
    idx_tr, idx_val = train_test_split(
        idx_trval, test_size=0.25, stratify=y[idx_trval], random_state=args.seed
    )

    summary_df, per_class_df, preds = run_five_strategy_comparison(
        X_bf.iloc[idx_tr], X_df.iloc[idx_tr], y[idx_tr],
        X_bf.iloc[idx_val], X_df.iloc[idx_val], y[idx_val],
        X_bf.iloc[idx_te], X_df.iloc[idx_te], y[idx_te],
        bf_feat_ms_per_cell=bf_feat_ms,
        df_feat_ms_per_cell=df_feat_ms,
        max_escalation=args.max_escalation,
        random_state=args.seed,
    )

    summary_df.to_csv(TABLES_DIR / "strategy_summary.csv", index=False)
    per_class_df.to_csv(TABLES_DIR / "per_class_recall.csv", index=False)

    present_labels = [c for c in CLASS_ORDER if c in set(y)]
    plot_tradeoff(summary_df)
    plot_confusion(
        y[idx_te],
        preds["random_forest__D_confidence_gated"],
        present_labels,
        "Normalized Confusion Matrix — Random Forest (Strategy D: Gated)",
    )
    plot_rare_class_recall(per_class_df, clf_name="random_forest")

    print("\n=== Strategy A–E Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
