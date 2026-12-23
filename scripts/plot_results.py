"""Regenerate polished BBBC048 publication figures from cached features and tables."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.gating import run_five_strategy_comparison  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

CLASS_ORDER = ["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]
COLORS = {
    "A_bf_only": "#1f77b4",
    "B_df_only": "#ff7f0e",
    "C_both_always": "#2ca02c",
    "D_confidence_gated": "#d62728",
    "E_random_matched_budget": "#9467bd",
}


def main() -> None:
    summary_df = pd.read_csv(TABLES_DIR / "strategy_summary.csv")
    per_class_df = pd.read_csv(TABLES_DIR / "per_class_recall.csv")

    # 1. Accuracy vs. compute budget (legend cleanly below axis)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=200)
    markers = {"logistic_regression": "o", "random_forest": "s"}
    short_clf = {"logistic_regression": "LogReg", "random_forest": "RF"}
    for _, row in summary_df.iterrows():
        clf_label = short_clf[row["classifier"]]
        strat_label = row["strategy"]
        ax.scatter(
            row["escalation_rate"] * 100.0,
            row["macro_f1"],
            s=95,
            marker=markers[row["classifier"]],
            color=COLORS[strat_label],
            edgecolors="white",
            linewidths=0.7,
            label=f"{clf_label} · {strat_label}",
        )
    ax.set_xlabel("Darkfield (Ch6) escalation rate (%)")
    ax.set_ylabel("Macro-F1 score")
    ax.set_title("Macro-F1 vs. Optical-Channel Compute Budget (BBBC048, n=6,454 test cells)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_cost_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Per-class recall for balanced Logistic Regression (with test support counts)
    sub = per_class_df[per_class_df["classifier"] == "logistic_regression"]
    strategies = [
        "A_bf_only",
        "B_df_only",
        "C_both_always",
        "D_confidence_gated",
        "E_random_matched_budget",
    ]
    piv = sub.pivot(index="class", columns="strategy", values="recall").reindex(CLASS_ORDER)[strategies]
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    x = np.arange(len(piv.index))
    w = 0.16
    for i, s in enumerate(strategies):
        ax.bar(x + (i - 2) * w, piv[s].to_numpy(), width=w, label=s, color=COLORS[s])

    labels = []
    for c in piv.index:
        n = int(sub[sub["class"] == c]["support"].iloc[0])
        labels.append(f"{c}\n(n={n})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-class recall (test split)")
    ax.set_title("Per-Class Recall Across Strategies A–E (Balanced Logistic Regression)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rare_class_recall.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion matrix for balanced Logistic Regression Strategy D (Confidence-gated)
    feat = pd.read_csv(PROCESSED_DIR / "bbbc048_features.csv", index_col="cell_uid")
    y = feat["class"].to_numpy()
    bf_cols = [c for c in feat.columns if c.startswith("bf_")]
    df_cols = [c for c in feat.columns if c.startswith("df_")]
    idx_trval, idx_te = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=42)
    idx_tr, idx_val = train_test_split(idx_trval, test_size=0.25, stratify=y[idx_trval], random_state=42)
    _, _, preds = run_five_strategy_comparison(
        feat.iloc[idx_tr][bf_cols],
        feat.iloc[idx_tr][df_cols],
        y[idx_tr],
        feat.iloc[idx_val][bf_cols],
        feat.iloc[idx_val][df_cols],
        y[idx_val],
        feat.iloc[idx_te][bf_cols],
        feat.iloc[idx_te][df_cols],
        y[idx_te],
        max_escalation=0.5,
        random_state=42,
    )
    cm = confusion_matrix(
        y[idx_te], preds["logistic_regression__D_confidence_gated"], labels=CLASS_ORDER, normalize="true"
    )
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title("Normalized Confusion Matrix — Balanced LogReg (Strategy D: Gated)", pad=12, fontsize=11)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_gated.png", bbox_inches="tight")
    plt.close(fig)

    print("Polished all 3 figures successfully.")


if __name__ == "__main__":
    main()
