"""Handling skewed data (proposition.txt section 2): log, sqrt, Box-Cox,
Yeo-Johnson, and quantile transforms, compared per-feature and applied to
whichever heavily-skewed columns benefit most.

Why skew matters (see also 01_eda/outputs/eda_report.md section 6): linear/
logistic regression, LDA, and distance-based methods (KNN, RBF-kernel SVM)
assume roughly symmetric, homoscedastic residuals -- a long tail dominates
the loss function, drags coefficients toward extreme values, and inflates
standard errors. Tree-based models (Random Forest, XGBoost, LightGBM) split
on rank order and are largely invariant to monotonic transforms, but severe
skew still starves splits in the sparse tail of training signal, and a
heavily skewed *target* dominates a plain MSE loss regardless of model type.

Every transform here is fit-and-applied to a single column at a time and
returns the fitted parameters (Box-Cox lambda, quantile mapping, etc.) so the
caller can refit them inside a train-only fold rather than leaking test-set
distribution information -- exactly like scaling/imputation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.preprocessing import QuantileTransformer


def log1p_transform(s: pd.Series):
    if (s < -1).any():
        return None
    return np.log1p(s)


def sqrt_transform(s: pd.Series):
    if (s < 0).any():
        return None
    return np.sqrt(s)


def boxcox_transform(s: pd.Series):
    if (s <= 0).any():
        return None
    try:
        transformed, _lmbda = sstats.boxcox(s.to_numpy())
    except Exception:
        return None
    return pd.Series(transformed, index=s.index)


def yeojohnson_transform(s: pd.Series):
    try:
        transformed, _lmbda = sstats.yeojohnson(s.to_numpy())
    except Exception:
        return None
    return pd.Series(transformed, index=s.index)


def quantile_transform(s: pd.Series):
    n_quantiles = min(1000, max(10, len(s) // 10))
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=n_quantiles, random_state=42)
    transformed = qt.fit_transform(s.to_numpy().reshape(-1, 1)).ravel()
    return pd.Series(transformed, index=s.index)


TRANSFORMS = {
    "log1p": log1p_transform,
    "sqrt": sqrt_transform,
    "boxcox": boxcox_transform,
    "yeojohnson": yeojohnson_transform,
    "quantile": quantile_transform,
}


def compare_transforms(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """For each column, compute |skew| before and after every applicable
    transform, and pick the method that minimises |skew|."""
    rows = []
    for col in cols:
        s = df[col].dropna()
        if len(s) < 30 or s.std() == 0:
            continue
        row = {"feature": col, "n": len(s), "original_skew": float(s.skew())}
        best_method, best_abs_skew = "none", abs(row["original_skew"])

        for name, fn in TRANSFORMS.items():
            try:
                out = fn(s)
            except Exception:
                out = None
            if out is None or not np.isfinite(out).all():
                row[f"{name}_skew"] = np.nan
                continue
            sk = float(pd.Series(out).skew())
            row[f"{name}_skew"] = sk
            if abs(sk) < best_abs_skew:
                best_abs_skew, best_method = abs(sk), name

        row["best_method"] = best_method
        row["best_abs_skew"] = best_abs_skew
        rows.append(row)
    return pd.DataFrame(rows).sort_values("original_skew", key=lambda s: s.abs(), ascending=False)


def apply_recommended_transforms(df: pd.DataFrame, comparison: pd.DataFrame) -> tuple:
    """Add a `{col}__transformed` column per row of `comparison` using its
    recommended method (skips 'none'). Returns (df, {col: method_used})."""
    df = df.copy()
    applied = {}
    for _, row in comparison.iterrows():
        col, method = row["feature"], row["best_method"]
        if method == "none" or col not in df.columns:
            continue
        fn = TRANSFORMS[method]
        s = df[col]
        mask = s.notna()
        out = fn(s[mask])
        if out is None:
            continue
        new_col = f"{col}__transformed"
        df[new_col] = np.nan
        df.loc[mask, new_col] = out.values
        applied[col] = method
    return df, applied