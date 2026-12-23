"""Evaluation of Strategies A/B/C/D for confidence-aware channel fusion.

Threshold selection for Strategy D is strictly performed on validation data
and applied unchanged to the held-out test set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List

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
    ms_per_cell: float
    threshold: float | None
    min_class_recall: float


def build_classifiers(random_state: int = 42) -> Dict[str, Pipeline]:
    """Return interpretable CPU-friendly baseline classifiers."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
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
        ),
    }


def _evaluate_predictions(
    strategy: str,
    classifier: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    elapsed_sec: float,
    escalation_rate: float,
    threshold: float | None = None,
) -> StrategyReport:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    ms_per_cell = (elapsed_sec / max(len(y_true), 1)) * 1000.0
    return StrategyReport(
        strategy=strategy,
        classifier=classifier,
        macro_f1=macro_f1,
        escalation_rate=float(escalation_rate),
        ms_per_cell=float(ms_per_cell),
        threshold=threshold,
        min_class_recall=float(np.min(per_class)) if len(per_class) else 0.0,
    )


def select_threshold_on_validation(
    bf_proba_val: np.ndarray,
    bf_pred_val: np.ndarray,
    fused_pred_val: np.ndarray,
    y_val: np.ndarray,
    grid: Iterable[float] | None = None,
    max_escalation: float = 0.5,
) -> float:
    """Pick the BF confidence threshold maximizing macro-F1 under an escalation cap."""
    thresholds = list(grid) if grid is not None else np.linspace(0.3, 0.99, 29).tolist()
    conf = bf_proba_val.max(axis=1)

    best_tau = 1.0
    best_score = -1.0
    for tau in thresholds:
        escalate = conf < tau
        if escalate.mean() > max_escalation:
            continue
        pred = np.where(escalate, fused_pred_val, bf_pred_val)
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    return best_tau


def run_strategy_comparison(
    X_bf_tr: pd.DataFrame,
    X_df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_bf_val: pd.DataFrame,
    X_df_val: pd.DataFrame,
    y_val: np.ndarray,
    X_bf_te: pd.DataFrame,
    X_df_te: pd.DataFrame,
    y_te: np.ndarray,
    max_escalation: float = 0.5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit and compare Strategies A (BF), B (DF), C (Both), and D (Gated)."""
    X_both_tr = pd.concat([X_bf_tr, X_df_tr], axis=1)
    X_both_val = pd.concat([X_bf_val, X_df_val], axis=1)
    X_both_te = pd.concat([X_bf_te, X_df_te], axis=1)

    rows: List[StrategyReport] = []
    for clf_name in build_classifiers(random_state=random_state):
        clf_bf = build_classifiers(random_state=random_state)[clf_name]
        clf_df = build_classifiers(random_state=random_state)[clf_name]
        clf_both = build_classifiers(random_state=random_state)[clf_name]

        clf_bf.fit(X_bf_tr, y_tr)
        clf_df.fit(X_df_tr, y_tr)
        clf_both.fit(X_both_tr, y_tr)

        # Strategy A: Brightfield only
        t0 = time.perf_counter()
        bf_proba_te = clf_bf.predict_proba(X_bf_te)
        bf_pred_te = clf_bf.classes_[bf_proba_te.argmax(axis=1)]
        t_a = time.perf_counter() - t0
        rows.append(_evaluate_predictions("A_bf_only", clf_name, y_te, bf_pred_te, t_a, 0.0))

        # Strategy B: Darkfield only
        t0 = time.perf_counter()
        df_pred_te = clf_df.predict(X_df_te)
        t_b = time.perf_counter() - t0
        rows.append(_evaluate_predictions("B_df_only", clf_name, y_te, df_pred_te, t_b, 1.0))

        # Strategy C: Both channels always
        t0 = time.perf_counter()
        both_pred_te = clf_both.predict(X_both_te)
        t_c = time.perf_counter() - t0
        rows.append(_evaluate_predictions("C_both_always", clf_name, y_te, both_pred_te, t_c, 1.0))

        # Strategy D: Tune threshold on validation set only
        bf_proba_val = clf_bf.predict_proba(X_bf_val)
        bf_pred_val = clf_bf.classes_[bf_proba_val.argmax(axis=1)]
        both_pred_val = clf_both.predict(X_both_val)
        tau = select_threshold_on_validation(
            bf_proba_val, bf_pred_val, both_pred_val, y_val, max_escalation=max_escalation
        )

        t0 = time.perf_counter()
        bf_p = clf_bf.predict_proba(X_bf_te)
        pred_d = clf_bf.classes_[bf_p.argmax(axis=1)].copy()
        esc_mask = bf_p.max(axis=1) < tau
        if esc_mask.any():
            pred_d[esc_mask] = clf_both.predict(X_both_te.loc[esc_mask])
        t_d = time.perf_counter() - t0

        rows.append(
            _evaluate_predictions(
                "D_confidence_gated",
                clf_name,
                y_te,
                pred_d,
                t_d,
                float(esc_mask.mean()),
                threshold=tau,
            )
        )

    return pd.DataFrame([r.__dict__ for r in rows])
