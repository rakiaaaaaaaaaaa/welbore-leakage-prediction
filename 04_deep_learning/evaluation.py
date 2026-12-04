"""Metrics and the mandatory MSE < Var(Y) theoretical gate.

Identical to `../03_classical_ml/evaluation.py` so deep and classical results
are directly comparable in the same table.
"""

import numpy as np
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
