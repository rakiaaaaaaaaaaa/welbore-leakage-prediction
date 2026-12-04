"""Shared helpers for loading the models step 6 interprets.

Scope decision: this stage interprets the best **classical** model per task
(step 3's saved joblib models), not the deep MTL model. SHAP's TreeExplainer,
sklearn's permutation_importance, and sklearn's partial_dependence all target
scikit-learn-compatible tabular estimators; the deep model's multi-input
(tabular + operation-history sequence) architecture would need separate
deep-learning-specific tooling (SHAP DeepExplainer/GradientExplainer,
attention-weight visualization) which is out of scope here. In practice this
isn't a real loss: step 5's comparison consistently favors tree ensembles on
this tabular data anyway.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

CLASSICAL_DIR = Path(__file__).resolve().parent.parent / "03_classical_ml" / "outputs"
PREPROCESSING_OUTPUTS = Path(__file__).resolve().parent.parent / "02_preprocessing" / "outputs"


def load_best_model(task: str):
    """task in {'q1', 'q2', 'q3'}."""
    model = joblib.load(CLASSICAL_DIR / "models" / f"{task}_best_model.joblib")
    features = joblib.load(CLASSICAL_DIR / "models" / f"{task}_features.joblib")
    return model, features


def q3_predicts_log_scale() -> bool:
    """Q3 has two candidate families (see 03_classical_ml/models.py): the
    log1p+squared-error family's saved model predicts on the log1p scale
    (needs expm1 at inference); the zero-inflated-severity family (Tweedie/
    Hurdle) predicts raw flow m3/d directly. Which one actually won varies
    run to run (confirmed: Hurdle won on one target, Decision Tree -- log1p
    family -- won on another), so this must be read from step 3's own
    marker file rather than assumed -- an earlier version of this stage
    hardcoded log1p unconditionally, which only "worked" by coincidence
    whenever a log1p-family model happened to win."""
    marker = CLASSICAL_DIR / "models" / "q3_best_model_transform.txt"
    if not marker.exists():
        return True  # matches the old hardcoded default if the marker predates this fix
    return marker.read_text().strip() == "expm1"


def unwrap_estimator(model):
    """If `model` is a Pipeline (Logistic Regression / Decision Tree / Random
    Forest builders wrap their estimator with an imputer, sometimes a
    scaler), return (final_estimator, preprocessing_pipeline_or_None).
    Gradient-boosting builders (HistGB/XGBoost/LightGBM/CatBoost) return the
    raw estimator directly and need no unwrapping."""
    if isinstance(model, Pipeline):
        preprocessing = Pipeline(model.steps[:-1])
        return model.steps[-1][1], preprocessing
    return model, None


def load_task_data(task: str, features: list) -> pd.DataFrame:
    """Reload the same row subset each task's model was trained on, so
    interpretability runs against in-distribution data."""
    df = pd.read_csv(PREPROCESSING_OUTPUTS / "model_ready_full.csv")
    if task == "q2":
        df = df[df[config.TARGET_Q1] == 1].copy()
    elif task == "q3":
        df = df[df[config.TARGET_Q1] == 1].dropna(subset=[config.TARGET_Q3]).copy()
    return df[[c for c in features if c in df.columns]]


def load_target(task: str) -> pd.Series:
    df = pd.read_csv(PREPROCESSING_OUTPUTS / "model_ready_full.csv")
    if task == "q1":
        return df[config.TARGET_Q1]
    if task == "q2":
        leaking = df[df[config.TARGET_Q1] == 1]
        return leaking[config.TARGET_Q2]
    leaking_q3 = df[df[config.TARGET_Q1] == 1].dropna(subset=[config.TARGET_Q3])
    return leaking_q3[config.TARGET_Q3].clip(lower=0)


def load_groups(task: str) -> pd.Series:
    df = pd.read_csv(PREPROCESSING_OUTPUTS / "model_ready_full.csv")
    if task == "q1":
        return df[config.GROUP_COL]
    if task == "q2":
        return df[df[config.TARGET_Q1] == 1][config.GROUP_COL]
    leaking_q3 = df[df[config.TARGET_Q1] == 1].dropna(subset=[config.TARGET_Q3])
    return leaking_q3[config.GROUP_COL]
