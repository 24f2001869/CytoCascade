"""Evaluation of Strategies A-E for confidence-aware brightfield/darkfield fusion.

Strategies:
  A: Brightfield (BF) only
  B: Darkfield (DF) only
  C: Both BF and DF always
  D: Confidence-gated DF escalation (threshold tuned strictly on validation data)
  E: Matched-budget random DF escalation (same escalation rate as Strategy D)

Methodological guarantees:
  - Explicit cell_id alignment check before concatenating BF and DF feature matrices.
  - Zero-escalation fallback when no validation threshold satisfies the escalation budget.
  - Separate reporting of feature-extraction latency vs. classifier-inference latency.
  - Per-class recall and support counts alongside macro-F1.
  - Multiclass Expected Calibration Error (ECE) and Brier score for confidence audit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class StrategyReport:
    strategy: str
    classifier: str
    macro_f1: float
    escalation_rate: float
    clf_ms_per_cell: float
    feat_ms_per_cell: float
    total_ms_per_cell: float
    threshold: float | None
    ece: float
    brier: float


def verify_cell_alignment(bf_ids: Iterable[object], df_ids: Iterable[object]) -> None:
    """Assert identical ordering and identity of cell IDs across BF and DF tables."""
    a = list(bf_ids)
    b = list(df_ids)
    if len(a) != len(b):
        raise ValueError(f"Channel length mismatch: BF={len(a)}, DF={len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            raise ValueError(f"Cell ID mismatch at index {i}: BF={x!r} vs DF={y!r}")


def multiclass_ece(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Multiclass Brier score (mean squared error between probability vector and one-hot)."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    one_hot = np.zeros_like(proba, dtype=float)
    for r, label in enumerate(y_true):
        one_hot[r, class_to_idx[label]] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def build_classifier(name: str, random_state: int = 42) -> Pipeline:
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                )
            ]
        )
    raise ValueError(f"Unknown classifier: {name}")


def select_threshold_on_validation(
    bf_proba_val: np.ndarray,
    bf_pred_val: np.ndarray,
    fused_pred_val: np.ndarray,
    y_val: np.ndarray,
    max_escalation: float = 0.5,
    grid: Iterable[float] | None = None,
) -> float:
    """Pick BF confidence threshold maximizing macro-F1 under escalation budget.

    Guarantees a zero-escalation fallback (tau = -inf) if no candidate satisfies the cap.
    """
    thresholds = list(grid) if grid is not None else np.linspace(0.25, 0.99, 30).tolist()
    conf = bf_proba_val.max(axis=1)

    # Zero-escalation baseline is always feasible
    best_tau = float("-inf")
    best_score = float(f1_score(y_val, bf_pred_val, average="macro", zero_division=0))

    for tau in thresholds:
        escalate = conf < tau
        if float(escalate.mean()) > max_escalation:
            continue
        pred = np.where(escalate, fused_pred_val, bf_pred_val)
        score = float(f1_score(y_val, pred, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    return best_tau


def run_five_strategy_comparison(
    X_bf_tr: pd.DataFrame,
    X_df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_bf_val: pd.DataFrame,
    X_df_val: pd.DataFrame,
    y_val: np.ndarray,
    X_bf_te: pd.DataFrame,
    X_df_te: pd.DataFrame,
    y_te: np.ndarray,
    bf_feat_ms_per_cell: float = 0.0,
    df_feat_ms_per_cell: float = 0.0,
    max_escalation: float = 0.5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """Run Strategies A-E and return (summary_df, per_class_df, predictions_dict)."""
    verify_cell_alignment(X_bf_tr.index, X_df_tr.index)
    verify_cell_alignment(X_bf_val.index, X_df_val.index)
    verify_cell_alignment(X_bf_te.index, X_df_te.index)

    X_both_tr = pd.concat([X_bf_tr, X_df_tr], axis=1)
    X_both_val = pd.concat([X_bf_val, X_df_val], axis=1)
    X_both_te = pd.concat([X_bf_te, X_df_te], axis=1)

    classes = np.sort(np.unique(y_tr))
    rng = np.random.default_rng(random_state)

    summary_rows: List[StrategyReport] = []
    per_class_rows: List[Dict[str, object]] = []
    preds_out: Dict[str, np.ndarray] = {}

    def record(
        strategy: str,
        clf_name: str,
        y_pred: np.ndarray,
        proba: np.ndarray,
        clf_elapsed_sec: float,
        esc_rate: float,
        feat_ms: float,
        threshold: float | None = None,
    ) -> None:
        macro_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
        clf_ms = (clf_elapsed_sec / max(len(y_te), 1)) * 1000.0
        ece = multiclass_ece(y_te, proba, classes)
        brier = multiclass_brier(y_te, proba, classes)
        summary_rows.append(
            StrategyReport(
                strategy=strategy,
                classifier=clf_name,
                macro_f1=macro_f1,
                escalation_rate=float(esc_rate),
                clf_ms_per_cell=float(clf_ms),
                feat_ms_per_cell=float(feat_ms),
                total_ms_per_cell=float(clf_ms + feat_ms),
                threshold=threshold,
                ece=ece,
                brier=brier,
            )
        )
        recalls = recall_score(y_te, y_pred, labels=classes, average=None, zero_division=0)
        for cls_label, rec in zip(classes, recalls):
            per_class_rows.append(
                {
                    "strategy": strategy,
                    "classifier": clf_name,
                    "class": cls_label,
                    "support": int((y_te == cls_label).sum()),
                    "recall": float(rec),
                }
            )
        preds_out[f"{clf_name}__{strategy}"] = y_pred

    for clf_name in ("logistic_regression", "random_forest"):
        clf_bf = build_classifier(clf_name, random_state=random_state)
        clf_df = build_classifier(clf_name, random_state=random_state)
        clf_both = build_classifier(clf_name, random_state=random_state)

        clf_bf.fit(X_bf_tr, y_tr)
        clf_df.fit(X_df_tr, y_tr)
        clf_both.fit(X_both_tr, y_tr)

        # A: Brightfield only
        t0 = time.perf_counter()
        bf_proba_te = clf_bf.predict_proba(X_bf_te)
        bf_pred_te = clf_bf.classes_[bf_proba_te.argmax(axis=1)]
        t_a = time.perf_counter() - t0
        record("A_bf_only", clf_name, bf_pred_te, bf_proba_te, t_a, 0.0, bf_feat_ms_per_cell)

        # B: Darkfield only
        t0 = time.perf_counter()
        df_proba_te = clf_df.predict_proba(X_df_te)
        df_pred_te = clf_df.classes_[df_proba_te.argmax(axis=1)]
        t_b = time.perf_counter() - t0
        record("B_df_only", clf_name, df_pred_te, df_proba_te, t_b, 1.0, df_feat_ms_per_cell)

        # C: Both channels always
        t0 = time.perf_counter()
        both_proba_te = clf_both.predict_proba(X_both_te)
        both_pred_te = clf_both.classes_[both_proba_te.argmax(axis=1)]
        t_c = time.perf_counter() - t0
        record(
            "C_both_always",
            clf_name,
            both_pred_te,
            both_proba_te,
            t_c,
            1.0,
            bf_feat_ms_per_cell + df_feat_ms_per_cell,
        )

        # D: Confidence-gated DF escalation (tuned strictly on validation set)
        bf_proba_val = clf_bf.predict_proba(X_bf_val)
        bf_pred_val = clf_bf.classes_[bf_proba_val.argmax(axis=1)]
        both_pred_val = clf_both.predict(X_both_val)
        tau = select_threshold_on_validation(
            bf_proba_val, bf_pred_val, both_pred_val, y_val, max_escalation=max_escalation
        )

        t0 = time.perf_counter()
        p_d = clf_bf.predict_proba(X_bf_te).copy()
        pred_d = clf_bf.classes_[p_d.argmax(axis=1)].copy()
        esc_mask = p_d.max(axis=1) < tau
        if esc_mask.any():
            both_sub = clf_both.predict_proba(X_both_te.loc[esc_mask])
            p_d[esc_mask] = both_sub
            pred_d[esc_mask] = clf_both.classes_[both_sub.argmax(axis=1)]
        t_d = time.perf_counter() - t0
        esc_rate = float(esc_mask.mean())
        record(
            "D_confidence_gated",
            clf_name,
            pred_d,
            p_d,
            t_d,
            esc_rate,
            bf_feat_ms_per_cell + esc_rate * df_feat_ms_per_cell,
            threshold=tau if np.isfinite(tau) else None,
        )

        # E: Matched-budget random escalation baseline (exact same count as D)
        n_esc = int(esc_mask.sum())
        rand_mask = np.zeros(len(y_te), dtype=bool)
        if n_esc > 0:
            chosen = rng.choice(len(y_te), size=n_esc, replace=False)
            rand_mask[chosen] = True

        t0 = time.perf_counter()
        p_e = clf_bf.predict_proba(X_bf_te).copy()
        pred_e = clf_bf.classes_[p_e.argmax(axis=1)].copy()
        if rand_mask.any():
            both_sub_e = clf_both.predict_proba(X_both_te.loc[rand_mask])
            p_e[rand_mask] = both_sub_e
            pred_e[rand_mask] = clf_both.classes_[both_sub_e.argmax(axis=1)]
        t_e = time.perf_counter() - t0
        record(
            "E_random_matched_budget",
            clf_name,
            pred_e,
            p_e,
            t_e,
            float(rand_mask.mean()),
            bf_feat_ms_per_cell + float(rand_mask.mean()) * df_feat_ms_per_cell,
            threshold=None,
        )

    summary_df = pd.DataFrame([r.__dict__ for r in summary_rows])
    per_class_df = pd.DataFrame(per_class_rows)
    return summary_df, per_class_df, preds_out
