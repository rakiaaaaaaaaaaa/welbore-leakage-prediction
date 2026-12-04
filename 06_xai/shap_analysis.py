"""SHAP: global (summary) and local (individual prediction) explanations.

Reused/extended from `../src/interpretability.py`. `TreeExplainer` is used
directly since every model this stage interprets ends up being a tree
ensemble in practice (step 5 consistently favors them on this tabular data);
falls back to the generic `shap.Explainer` (auto-selects an appropriate
algorithm, e.g. linear) if the model isn't tree-based, and returns None with
a reason string if SHAP can't handle it at all rather than crashing the run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _extract_positive_class(shap_values):
    """Normalise TreeExplainer's various output shapes (list-of-arrays for
    older SHAP/multiclass, 3D array for some binary-classifier paths) down
    to a single (n_samples, n_features) array for the positive class."""
    if isinstance(shap_values, list):
        return shap_values[-1]
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        return shap_values[:, :, -1]
    return shap_values


def compute_shap_values(estimator, X: pd.DataFrame, sample_n: int = 5000, random_state: int = 42):
    """Returns (summary_df, shap_values_array, X_sample, explainer) or
    (None, None, None, error_message) if SHAP fails for this estimator."""
    X_sample = X.sample(min(sample_n, len(X)), random_state=random_state) if len(X) > sample_n else X
    try:
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_sample)
    except Exception:
        try:
            explainer = shap.Explainer(estimator, X_sample)
            out = explainer(X_sample)
            shap_values = out.values
        except Exception as e:
            return None, None, None, f"SHAP could not explain this estimator: {e}"

    shap_values = _extract_positive_class(shap_values)
    mean_abs = np.abs(shap_values).mean(axis=0)
    summary = pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    return summary, shap_values, X_sample, explainer


def explain_instance(explainer, instance: pd.DataFrame):
    """Local SHAP values for one row (single-row DataFrame, same columns as
    training data) -- for a waterfall/force plot."""
    try:
        values = explainer.shap_values(instance)
    except Exception:
        values = explainer(instance).values
    return _extract_positive_class(values)
