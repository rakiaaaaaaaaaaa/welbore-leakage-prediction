"""Global feature importance: native (impurity/gain-based) + permutation.

Native importance is cheap but biased toward high-cardinality/continuous
features and doesn't reflect held-out generalization. Permutation importance
(reused from `../src/interpretability.py`) is model-agnostic, computed on a
held-out grouped split, and directly comparable across model types --
reported as the primary global-importance view; native importance is shown
alongside as a sanity check, not the headline number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit


def native_importance(estimator, feature_names: list) -> pd.DataFrame | None:
    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        imp = np.abs(np.ravel(estimator.coef_))
    else:
        return None
    return pd.DataFrame({"feature": feature_names, "native_importance": imp}).sort_values(
        "native_importance", ascending=False
    ).reset_index(drop=True)


def compute_permutation_importance(model, X: pd.DataFrame, y, groups, scoring: str,
                                    n_repeats: int = 5, test_size: float = 0.2,
                                    random_state: int = 42) -> pd.DataFrame:
    """`model` here is the full pipeline/estimator as trained (imputation
    happens inside it if it's a Pipeline) -- permutation_importance re-scores
    the held-out split by shuffling one raw column at a time."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    _, holdout_idx = next(splitter.split(X, y, groups))
    X_holdout, y_holdout = X.iloc[holdout_idx], np.asarray(y)[holdout_idx]

    result = permutation_importance(
        model, X_holdout, y_holdout, scoring=scoring, n_repeats=n_repeats,
        random_state=random_state, n_jobs=1,
    )
    return pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
