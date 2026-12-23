"""Unit tests for alignment, zero-escalation fallback, and Strategies A-E."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.gating import (  # noqa: E402
    run_five_strategy_comparison,
    select_threshold_on_validation,
    verify_cell_alignment,
)


class TestGatingProtocol(unittest.TestCase):
    def test_verify_cell_alignment_rejects_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            verify_cell_alignment(["c1", "c2"], ["c2", "c1"])

    def test_zero_escalation_fallback(self) -> None:
        proba = np.array([[0.9, 0.1], [0.8, 0.2]])
        pred = np.array([0, 0])
        fused = np.array([0, 1])
        y = np.array([0, 1])
        # max_escalation = 0.0 forces zero escalation (-inf)
        tau = select_threshold_on_validation(proba, pred, fused, y, max_escalation=0.0)
        self.assertEqual(tau, float("-inf"))

    def test_five_strategies_present_and_matched_budget(self) -> None:
        rng = np.random.default_rng(0)
        n_tr, n_val, n_te = 60, 30, 30
        X_bf_tr = pd.DataFrame(rng.normal(size=(n_tr, 3)), index=[f"tr_{i}" for i in range(n_tr)])
        X_df_tr = pd.DataFrame(rng.normal(size=(n_tr, 3)), index=X_bf_tr.index)
        y_tr = rng.choice(["G1", "S", "M"], size=n_tr)

        X_bf_val = pd.DataFrame(rng.normal(size=(n_val, 3)), index=[f"va_{i}" for i in range(n_val)])
        X_df_val = pd.DataFrame(rng.normal(size=(n_val, 3)), index=X_bf_val.index)
        y_val = rng.choice(["G1", "S", "M"], size=n_val)

        X_bf_te = pd.DataFrame(rng.normal(size=(n_te, 3)), index=[f"te_{i}" for i in range(n_te)])
        X_df_te = pd.DataFrame(rng.normal(size=(n_te, 3)), index=X_bf_te.index)
        y_te = rng.choice(["G1", "S", "M"], size=n_te)

        summary, per_class, _ = run_five_strategy_comparison(
            X_bf_tr, X_df_tr, y_tr,
            X_bf_val, X_df_val, y_val,
            X_bf_te, X_df_te, y_te,
            max_escalation=0.5,
        )
        self.assertEqual(set(summary["strategy"]), {
            "A_bf_only", "B_df_only", "C_both_always", "D_confidence_gated", "E_random_matched_budget"
        })
        for clf in summary["classifier"].unique():
            sub = summary[summary["classifier"] == clf].set_index("strategy")
            self.assertAlmostEqual(
                sub.loc["D_confidence_gated", "escalation_rate"],
                sub.loc["E_random_matched_budget", "escalation_rate"],
            )
        self.assertIn("support", per_class.columns)
        self.assertIn("recall", per_class.columns)


if __name__ == "__main__":
    unittest.main()
