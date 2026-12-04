"""Prediction logic for both model families.

Classical: task-specific sklearn/LightGBM model, one task at a time.
Deep: a single WellLeakageMTL forward pass yields all three task
predictions together (that's the point of the shared-trunk architecture).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

import config as cfg

sys.path.insert(0, str(cfg.PROJECT_ROOT / "04_deep_learning"))
import losses as deep_losses  # noqa: E402
import data_prep as deep_data_prep  # noqa: E402


def predict_classical(task: str, row: dict, res) -> dict:
    features = res.classical_features[task]
    X = pd.DataFrame([[row.get(c, np.nan) for c in features]], columns=features)
    model = res.classical_models[task]

    if task == "q1":
        proba = float(model.predict_proba(X)[:, 1][0])
        return {"leak_probability": proba, "predicted_class": int(proba >= 0.5)}

    if task == "q2":
        pred = max(float(model.predict(X)[0]), 0.0)
        return {"predicted_days_to_leak": pred}

    pred = float(model.predict(X)[0])
    if res.q3_log_scale:
        pred = float(np.expm1(pred))
    return {"predicted_flow_m3d": max(pred, 0.0)}


def predict_deep(row: dict, op_history: list, res) -> dict:
    tab_features = res.deep_tabular_features
    tab_raw = np.array([[row.get(c, np.nan) for c in tab_features]], dtype=float)
    col_median = res.medians.reindex(tab_features).fillna(0.0).values
    nan_mask = np.isnan(tab_raw)
    tab_raw[nan_mask] = np.take(col_median, np.where(nan_mask)[1])
    tab_scaled = res.deep_tab_scaler.transform(tab_raw)

    age_val = row.get("age_days", None)
    if age_val is None or (isinstance(age_val, float) and np.isnan(age_val)):
        age_val = float(res.medians.get("age_days", 0.0))
    age_raw = np.array([[float(age_val)]])
    age_scaled = res.deep_age_scaler.transform(age_raw).ravel()

    op_history = op_history or []
    tokens = [h.get("op_type", "") for h in op_history if h.get("op_type")]
    ages = [float(h.get("age_days", 0.0)) for h in op_history if h.get("op_type")]
    ids, ages_p, length = deep_data_prep.encode_sequence(tokens, ages, res.deep_vocab)

    tab_x = torch.tensor(tab_scaled, dtype=torch.float32)
    age_d = torch.tensor(age_scaled, dtype=torch.float32)
    seq_ids = torch.tensor([ids], dtype=torch.long)
    seq_ages = torch.tensor([ages_p], dtype=torch.float32)
    seq_len = torch.tensor([length], dtype=torch.long)

    with torch.no_grad():
        q1_logit, q2_hazard, q3_zero_logit, q3_mag = res.deep_model(tab_x, age_d, seq_ids, seq_ages, seq_len)

    q1_proba = float(torch.sigmoid(q1_logit)[0])
    q2_expected = float(deep_losses.expected_time_from_hazard(q2_hazard, res.deep_bin_edges)[0])
    q3_flow = float(deep_losses.hurdle_q3_predict(q3_zero_logit, q3_mag)[0])

    return {
        "leak_probability": q1_proba,
        "predicted_class": int(q1_proba >= 0.5),
        "predicted_days_to_leak": max(q2_expected, 0.0),
        "predicted_flow_m3d": max(q3_flow, 0.0),
    }


def predict_classical_batch(task: str, df: pd.DataFrame, res) -> pd.DataFrame:
    features = res.classical_features[task]
    X = df.reindex(columns=features)
    model = res.classical_models[task]

    out = df.copy()
    if task == "q1":
        out["leak_probability"] = model.predict_proba(X)[:, 1]
        out["predicted_class"] = (out["leak_probability"] >= 0.5).astype(int)
    elif task == "q2":
        out["predicted_days_to_leak"] = np.clip(model.predict(X), 0, None)
    else:
        pred = model.predict(X)
        if res.q3_log_scale:
            pred = np.expm1(pred)
        out["predicted_flow_m3d"] = np.clip(pred, 0, None)
    return out
