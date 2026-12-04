"""LIME: local surrogate explanations for individual predictions.

A different mechanism from SHAP (perturb-and-fit-a-local-linear-model,
vs. SHAP's game-theoretic attribution) -- included alongside SHAP per
proposition.txt listing them separately, and useful as a cross-check:
if SHAP and LIME agree on what drives a given prediction, that's a much
stronger signal than either alone.

LIME's internal feature-discretization statistics need a NaN-free background
sample, so `training_background` is median-imputed once up front (prediction
itself still goes through the real model/pipeline, which handles NaN
natively for the tree ensembles this stage targets -- only LIME's own
perturbation bookkeeping needs the imputed copy).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer


def build_explainer(X_background: pd.DataFrame, mode: str, class_names=None, random_state: int = 42):
    background_imputed = X_background.fillna(X_background.median(numeric_only=True))
    return LimeTabularExplainer(
        background_imputed.values, feature_names=list(X_background.columns), mode=mode,
        class_names=class_names, discretize_continuous=True, random_state=random_state,
    ), background_imputed


def explain_instance(explainer, instance_row: pd.Series, predict_fn, num_features: int = 10):
    """`predict_fn` must accept a 2D numpy array and return predict_proba-style
    output for classification or a 1D array for regression (sklearn/LightGBM/
    XGBoost/CatBoost estimators' `.predict_proba`/`.predict` both work as-is)."""
    row = instance_row.fillna(instance_row.median()).values
    return explainer.explain_instance(row, predict_fn, num_features=num_features)


def explanation_to_frame(explanation) -> pd.DataFrame:
    return pd.DataFrame(explanation.as_list(), columns=["rule", "weight"])
