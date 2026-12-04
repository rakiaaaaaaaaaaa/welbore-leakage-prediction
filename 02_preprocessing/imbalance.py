"""Class imbalance handling for Q1 (proposition.txt section 2): SMOTE,
ADASYN, random over/undersampling, and class weights.

As with scaling (see scaling.py), resampling is demonstrated here on a
single held-out split for the report, but must be refit *inside* each CV
training fold at modeling time -- resampling before splitting would let
synthetic points derived from a test-fold well leak into training. Class
weights avoid this concern entirely (they don't touch the data), which is
why the original pipeline's classical models use `class_weight="balanced"`
rather than a resampler; SMOTE/ADASYN/random sampling are provided here as
the alternatives proposition.txt asks for and compared on equal footing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight

RESAMPLERS = {
    "smote": lambda rs: SMOTE(random_state=rs),
    "adasyn": lambda rs: ADASYN(random_state=rs),
    "random_over": lambda rs: RandomOverSampler(random_state=rs),
    "random_under": lambda rs: RandomUnderSampler(random_state=rs),
}


def compute_class_weights(y: pd.Series) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def demo_resampling(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> pd.DataFrame:
    """Impute (train-fold median, for the demo only) then run every resampler,
    reporting the resulting class balance and row count."""
    X = X.loc[:, X.notna().any(axis=0)]  # SimpleImputer silently drops all-NaN columns from its output
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    rows = [{
        "method": "none (original)",
        "n_rows": len(y),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "positive_pct": float((y == 1).mean() * 100),
    }]

    for name, builder in RESAMPLERS.items():
        sampler = builder(random_state)
        try:
            X_res, y_res = sampler.fit_resample(X_imp, y)
        except Exception as e:
            rows.append({"method": name, "n_rows": None, "n_positive": None,
                          "n_negative": None, "positive_pct": None, "error": str(e)})
            continue
        rows.append({
            "method": name,
            "n_rows": len(y_res),
            "n_positive": int((y_res == 1).sum()),
            "n_negative": int((y_res == 0).sum()),
            "positive_pct": float((y_res == 1).mean() * 100),
        })

    weights = compute_class_weights(y)
    rows.append({"method": "class_weight (no resampling)", "n_rows": len(y),
                  "n_positive": int((y == 1).sum()), "n_negative": int((y == 0).sum()),
                  "positive_pct": float((y == 1).mean() * 100),
                  "note": f"class_weight dict: {weights}"})

    return pd.DataFrame(rows)