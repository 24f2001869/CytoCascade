"""Multi-seed statistical rigor for gated-cytometry (5 independent stratified splits).

Produces:
  - results/tables/multiseed_pareto_stats.csv
  - results/tables/mitotic_binary_metrics.csv
  - results/figures/pareto_gating_multiseed.png
  - results/figures/mitotic_vs_interphase_auc.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

SEEDS = [42, 43, 44, 45, 46]
BUDGETS = [0.0, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0]
MITOTIC = {"Prophase", "Metaphase", "Anaphase", "Telophase"}


def shannon_entropy(proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def route_by_score(
    scores: np.ndarray,
    bf_pred: np.ndarray,
    both_pred: np.ndarray,
    budget: float,
) -> np.ndarray:
    """Escalate the top `budget` fraction with highest uncertainty score to `both_pred`."""
    n = len(scores)
    k = int(round(budget * n))
    if k <= 0:
        return bf_pred.copy()
    if k >= n:
        return both_pred.copy()
    out = bf_pred.copy()
    esc_idx = np.argsort(scores)[-k:]
    out[esc_idx] = both_pred[esc_idx]
    return out


def main() -> None:
    feat = pd.read_csv(PROCESSED_DIR / "bbbc048_features.csv", index_col="cell_uid")
    y_all = feat["class"].to_numpy()
    y_bin_all = np.isin(y_all, list(MITOTIC)).astype(int)
    bf_cols = [c for c in feat.columns if c.startswith("bf_")]
    df_cols = [c for c in feat.columns if c.startswith("df_")]
    both_cols = bf_cols + df_cols

    pareto_rows: List[Dict[str, object]] = []
    bin_rows: List[Dict[str, object]] = []
    roc_store: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pr_store: Dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=0.25, stratify=y_all, random_state=seed)

        clf_bf = make_logreg().fit(feat.iloc[idx_tr][bf_cols], y_all[idx_tr])
        clf_df = make_logreg().fit(feat.iloc[idx_tr][df_cols], y_all[idx_tr])
        clf_both = make_logreg().fit(feat.iloc[idx_tr][both_cols], y_all[idx_tr])

        p_bf = clf_bf.predict_proba(feat.iloc[idx_te][bf_cols])
        p_both = clf_both.predict_proba(feat.iloc[idx_te][both_cols])
        pred_bf = clf_bf.classes_[p_bf.argmax(axis=1)]
        pred_both = clf_both.classes_[p_both.argmax(axis=1)]
        y_te = y_all[idx_te]

        unc_conf = 1.0 - p_bf.max(axis=1)
        unc_ent = shannon_entropy(p_bf)
        rand_score = rng.random(len(y_te))

        for b in BUDGETS:
            for strat_name, sc in [
                ("confidence_gating", unc_conf),
                ("entropy_gating", unc_ent),
                ("random_matched_budget", rand_score),
            ]:
                pr = route_by_score(sc, pred_bf, pred_both, b)
                pareto_rows.append(
                    {
                        "seed": seed,
                        "budget": b,
                        "strategy": strat_name,
                        "macro_f1": float(f1_score(y_te, pr, average="macro", zero_division=0)),
                    }
                )

        # High-power binary task: Mitotic vs. Interphase
        y_bin_te = y_bin_all[idx_te]
        for ch_name, cols in [("BF only (Ch3)", bf_cols), ("DF only (Ch6)", df_cols), ("Both (Ch3+Ch6)", both_cols)]:
            cb = make_logreg().fit(feat.iloc[idx_tr][cols], y_bin_all[idx_tr])
            probs = cb.predict_proba(feat.iloc[idx_te][cols])[:, 1]
            roc_auc = float(roc_auc_score(y_bin_te, probs))
            pr_auc = float(average_precision_score(y_bin_te, probs))
            bin_rows.append({"seed": seed, "channel": ch_name, "roc_auc": roc_auc, "pr_auc": pr_auc})
            if seed == SEEDS[0]:
                fpr, tpr, _ = roc_curve(y_bin_te, probs)
                prec, rec, _ = precision_recall_curve(y_bin_te, probs)
                roc_store[ch_name] = (fpr, tpr)
                pr_store[ch_name] = (rec, prec)

    pareto_df = pd.DataFrame(pareto_rows)
    agg = (
        pareto_df.groupby(["strategy", "budget"], as_index=False)["macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Paired difference tests: confidence_gating vs random_matched_budget
    stat_rows = []
    for b in [0.20, 0.35, 0.50, 0.65, 0.80]:
        c_vals = pareto_df[(pareto_df["strategy"] == "confidence_gating") & (pareto_df["budget"] == b)].sort_values("seed")["macro_f1"].to_numpy()
        e_vals = pareto_df[(pareto_df["strategy"] == "entropy_gating") & (pareto_df["budget"] == b)].sort_values("seed")["macro_f1"].to_numpy()
        r_vals = pareto_df[(pareto_df["strategy"] == "random_matched_budget") & (pareto_df["budget"] == b)].sort_values("seed")["macro_f1"].to_numpy()
        diff_cr = c_vals - r_vals
        diff_er = e_vals - r_vals
        t_stat, t_p = stats.ttest_rel(c_vals, r_vals)
        stat_rows.append(
            {
                "budget": b,
                "conf_mean": float(c_vals.mean()),
                "conf_sd": float(c_vals.std(ddof=1)),
                "ent_mean": float(e_vals.mean()),
                "ent_sd": float(e_vals.std(ddof=1)),
                "rand_mean": float(r_vals.mean()),
                "rand_sd": float(r_vals.std(ddof=1)),
                "diff_conf_minus_rand_mean": float(diff_cr.mean()),
                "diff_ent_minus_rand_mean": float(diff_er.mean()),
                "paired_t_p_conf_vs_rand": float(t_p),
            }
        )
    stat_df = pd.DataFrame(stat_rows)
    agg.to_csv(TABLES_DIR / "multiseed_pareto_stats.csv", index=False)
    stat_df.to_csv(TABLES_DIR / "multiseed_gating_tests.csv", index=False)

    bin_df = pd.DataFrame(bin_rows)
    bin_summary = bin_df.groupby("channel", as_index=False)[["roc_auc", "pr_auc"]].agg(["mean", "std"]).reset_index()
    bin_df.to_csv(TABLES_DIR / "mitotic_binary_metrics.csv", index=False)

    # Plot 1: Multi-seed Pareto frontier
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=200)
    styles = [
        ("confidence_gating", "Confidence gating (1 − max p)", "#d62728", "o"),
        ("entropy_gating", "Entropy gating (Shannon H)", "#1f77b4", "s"),
        ("random_matched_budget", "Matched-budget random baseline", "#7f7f7f", "^"),
    ]
    for strat, label, color, marker in styles:
        sub = agg[agg["strategy"] == strat].sort_values("budget")
        x = sub["budget"].to_numpy() * 100.0
        m = sub["mean"].to_numpy()
        s = sub["std"].fillna(0.0).to_numpy()
        ax.plot(x, m, marker=marker, ms=5, lw=1.8, color=color, label=label)
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.16)

    ax.set_xlabel("Darkfield (Ch6) escalation budget (%)")
    ax.set_ylabel("Macro-F1 (mean ± 1 SD across 5 seeds)")
    ax.set_title("Multi-Seed Gating Pareto Frontier (BBBC048, Balanced LogReg)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.3, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pareto_gating_multiseed.png")
    plt.close(fig)

    # Plot 2: Mitotic vs Interphase ROC and PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=200)
    ch_colors = {"BF only (Ch3)": "#1f77b4", "DF only (Ch6)": "#ff7f0e", "Both (Ch3+Ch6)": "#2ca02c"}
    for ch in ("BF only (Ch3)", "DF only (Ch6)", "Both (Ch3+Ch6)"):
        sub_b = bin_df[bin_df["channel"] == ch]
        fpr, tpr = roc_store[ch]
        rec, prec = pr_store[ch]
        ax1.plot(fpr, tpr, lw=1.7, color=ch_colors[ch], label=f"{ch} (AUC={sub_b['roc_auc'].mean():.3f}±{sub_b['roc_auc'].std():.3f})")
        ax2.plot(rec, prec, lw=1.7, color=ch_colors[ch], label=f"{ch} (AP={sub_b['pr_auc'].mean():.3f}±{sub_b['pr_auc'].std():.3f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("Mitotic vs. Interphase ROC (716 vs. 31,550 cells)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.6, loc="lower right", frameon=True)

    prevalence = y_bin_all.mean()
    ax2.axhline(prevalence, color="k", linestyle="--", lw=0.9, alpha=0.5, label=f"Chance (prevalence={prevalence:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Mitotic vs. Interphase Precision–Recall")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.6, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mitotic_vs_interphase_auc.png")
    plt.close(fig)

    print("=== Multi-Seed Gating Paired Tests (5 seeds) ===")
    print(stat_df.to_string(index=False))
    print("\n=== Mitotic vs. Interphase Binary Metrics (5 seeds) ===")
    print(bin_summary.to_string(index=False))


if __name__ == "__main__":
    main()
