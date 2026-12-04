"""Scaling and normalization (proposition.txt section 2).

Scalers are fit on a train split only and applied to test, demonstrating the
effect for the report -- but note this stage does **not** bake a globally
scaled dataset into the saved model-ready CSV. Scaling belongs inside each
CV fold's pipeline (see the original project's `modeling_classical.py`,
reused as-is in 03_classical_ml): fitting a scaler on the full dataset before
splitting would leak test-set distribution statistics into training. Tree
models (Random Forest, XGBoost, LightGBM) are scale-invariant and skip this
entirely; only linear/distance-based models need it.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


def demo_scaling(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list, kind: str = "standard") -> pd.DataFrame:
    scaler = SCALERS[kind]()
    train = train_df[cols].fillna(train_df[cols].median())
    test = test_df[cols].fillna(train_df[cols].median())  # impute with TRAIN median, never test's own

    scaler.fit(train)
    train_scaled = pd.DataFrame(scaler.transform(train), columns=cols)
    test_scaled = pd.DataFrame(scaler.transform(test), columns=cols)

    rows = []
    for col in cols:
        rows.append({
            "feature": col,
            "train_mean_before": train[col].mean(), "train_std_before": train[col].std(),
            "train_mean_after": train_scaled[col].mean(), "train_std_after": train_scaled[col].std(),
            "test_mean_before": test[col].mean(), "test_std_before": test[col].std(),
            "test_mean_after": test_scaled[col].mean(), "test_std_after": test_scaled[col].std(),
        })
    return pd.DataFrame(rows)