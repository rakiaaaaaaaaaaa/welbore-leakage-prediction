"""Partial Dependence Plots: how the prediction changes as one feature
varies, averaging over all other features' observed joint distribution.

Global explanation, complementary to SHAP/permutation importance -- those
say *how much* a feature matters, PDP shows *which direction and shape*
(monotonic, threshold effect, non-monotonic, etc).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay


def plot_pdp_grid(estimator, X, features: list, outdir: Path, name: str, kind: str = "average") -> str:
    """`features`: list of column names (top-N by importance, typically).
    `estimator` must be the fitted sklearn-compatible model whose `.predict`/
    `.predict_proba` operates directly on `X`'s columns (i.e. already
    unwrapped from any outer Pipeline if `X` is raw/un-preprocessed)."""
    n = len(features)
    # sklearn's PartialDependenceDisplay refuses integer-dtype columns
    # outright (raises rather than just rounding) -- many of this project's
    # features are legitimately int64 (counts, __missing flags, spud_decade)
    # and can still be top-N by importance, so cast the whole frame
    # defensively rather than silently skipping PDP for any task whose top
    # features happen to include one (confirmed: broke Q1's PDP entirely).
    X = X.astype("float64")
    fig, ax = plt.subplots(figsize=(4.5 * min(n, 3), 4 * ((n - 1) // 3 + 1)))
    PartialDependenceDisplay.from_estimator(
        estimator, X, features=features, kind=kind, ax=ax, n_jobs=-1, grid_resolution=40,
    )
    fig.suptitle("Partial Dependence -- top features", y=1.02)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)
