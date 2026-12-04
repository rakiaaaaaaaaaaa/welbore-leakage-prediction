"""Metrics and the mandatory MSE < Var(Y) theoretical gate.

The gate: for Q2/Q3 regression, any model that can't beat the trivial
mean-predicting baseline (MSE >= Var(Y), equivalently R2 <= 0 on held-out
data) is non-informative and should trigger a ranking-based fallback rather
than being reported as a point-prediction result (see `../../guide.md`
section 8 / `../../src/plan_b.py`).

`precision_recall_at_topk` answers the practically-actionable question a
regulator actually has: "if we can only inspect the riskiest K% of wells,
how many of the true leakers do we catch?" -- AUPRC summarizes the whole
ranking, this shows what it means at operating points that matter.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score, mean_squared_error


def classification_metrics(y_true, y_proba) -> dict:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    mask = np.isfinite(y_proba)
    return {
        "AUPRC": float(average_precision_score(y_true[mask], y_proba[mask])),
        "AUROC": float(roc_auc_score(y_true[mask], y_proba[mask])),
    }


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    y_true, y_pred = y_true[mask], y_pred[mask]

    mse = mean_squared_error(y_true, y_pred)
    var_y = np.var(y_true)
    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {
        "R2": float(r2), "RMSE": rmse, "MSE": float(mse),
        "Var_Y": float(var_y), "gate_pass": bool(mse < var_y),
    }


def precision_recall_at_topk(y_true, y_proba, k_fractions=(0.05, 0.10, 0.20)) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    mask = np.isfinite(y_proba)
    y_true, y_proba = y_true[mask], y_proba[mask]
    n = len(y_true)
    total_positive = int(y_true.sum())
    order = np.argsort(-y_proba)

    rows = []
    for k in k_fractions:
        n_flagged = max(1, int(round(n * k)))
        flagged_idx = order[:n_flagged]
        tp = int(y_true[flagged_idx].sum())
        rows.append({
            "top_k_pct": k * 100, "n_flagged": n_flagged, "n_true_positive": tp,
            "precision": tp / n_flagged,
            "recall": tp / total_positive if total_positive else float("nan"),
        })
    return pd.DataFrame(rows)


def calibration_table(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    mask = np.isfinite(y_proba)
    prob_true, prob_pred = calibration_curve(y_true[mask], y_proba[mask], n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted_prob": prob_pred, "observed_frequency": prob_true})


def build_classification_table(oof_results: dict, y_true) -> pd.DataFrame:
    rows = []
    for name, res in oof_results.items():
        m = classification_metrics(y_true, res["oof_predictions"])
        rows.append({"Model": name, **m})
    return pd.DataFrame(rows).sort_values("AUPRC", ascending=False).reset_index(drop=True)


def build_regression_table(oof_results: dict, y_true) -> pd.DataFrame:
    rows = []
    for name, res in oof_results.items():
        m = regression_metrics(y_true, res["oof_predictions"])
        rows.append({"Model": name, **m})
    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
