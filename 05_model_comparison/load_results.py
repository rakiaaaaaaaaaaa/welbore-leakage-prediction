"""Load step 3 (classical) and step 4 (deep) results for side-by-side comparison.

Important asymmetry to keep in mind throughout this stage: classical models'
predictions are honest 5-fold **out-of-fold** predictions covering the full
510,397-row dataset (Q1) or its leaking-wells subset (Q2/Q3); deep models are
evaluated on a single **15% held-out validation split** only. Metrics from
the two are still comparable (both are held-out performance estimates), but
their raw prediction arrays have different row counts/identities -- so
prediction-level comparisons (ROC/PR curves, scatter plots) are computed
separately per source and overlaid, never concatenated into one array.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CLASSICAL_DIR = Path(__file__).resolve().parent.parent / "03_classical_ml" / "outputs" / "tables"
DEEP_DIR = Path(__file__).resolve().parent.parent / "04_deep_learning" / "outputs" / "tables"

CLASSICAL_METRICS_FILE = {
    "q1": "q1_classification_results.csv",
    "q2": "q2_regression_results.csv",
    "q3": "q3_regression_results.csv",
}
CLASSICAL_PRED_FILE = {
    "q1": "q1_oof_predictions.csv", "q2": "q2_oof_predictions.csv", "q3": "q3_oof_predictions.csv",
}
DEEP_METRICS_FILE = {"q1": "q1_deep_results.csv", "q2": "q2_deep_results.csv", "q3": "q3_deep_results.csv"}
DEEP_PRED_FILE = {
    "q1": "q1_val_predictions.csv", "q2": "q2_val_predictions.csv", "q3": "q3_val_predictions.csv",
}


def _read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_leaderboard(task: str) -> pd.DataFrame:
    """Merged classical + deep metrics table for one task, tagged by Source."""
    frames = []
    classical = _read_if_exists(CLASSICAL_DIR / CLASSICAL_METRICS_FILE[task])
    if classical is not None:
        classical = classical.copy()
        classical["Source"] = "Classical"
        frames.append(classical)
    deep = _read_if_exists(DEEP_DIR / DEEP_METRICS_FILE[task])
    if deep is not None:
        deep = deep.copy()
        deep["Source"] = "Deep"
        frames.append(deep)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    sort_col = "AUPRC" if task == "q1" else "R2"
    return combined.sort_values(sort_col, ascending=False).reset_index(drop=True)


def load_predictions(task: str) -> dict:
    """{'classical': df or None, 'deep': df or None} -- each has a 'y_true'
    column plus one column per model, but the two frames are NOT the same
    rows/length (see module docstring) and must not be merged."""
    return {
        "classical": _read_if_exists(CLASSICAL_DIR / CLASSICAL_PRED_FILE[task]),
        "deep": _read_if_exists(DEEP_DIR / DEEP_PRED_FILE[task]),
    }


def model_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != "y_true"]