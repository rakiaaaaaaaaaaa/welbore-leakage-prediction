"""Serves step 6's precomputed XAI outputs (tables + figure files) -- this
stage never re-runs SHAP/LIME/PDP on the fly, it reads what run_xai.py
already produced.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config as cfg

TABLES_DIR = cfg.XAI_DIR / "tables"
FIGURES_DIR = cfg.XAI_DIR / "figures"


def _read_csv_top(path: Path, n: int = 15) -> list:
    if not path.exists():
        return []
    return pd.read_csv(path).head(n).to_dict(orient="records")


def importance_summary(task: str) -> dict:
    return {
        "task": task,
        "permutation_importance": _read_csv_top(TABLES_DIR / f"{task}_permutation_importance.csv"),
        "native_importance": _read_csv_top(TABLES_DIR / f"{task}_native_importance.csv"),
        "shap_summary": _read_csv_top(TABLES_DIR / f"{task}_shap_summary.csv"),
    }


def list_figures(task: str) -> list:
    if not FIGURES_DIR.exists():
        return []
    return sorted(p.name for p in FIGURES_DIR.glob(f"{task}_*.png"))


def figure_path(filename: str) -> Path | None:
    path = (FIGURES_DIR / filename).resolve()
    if FIGURES_DIR.resolve() not in path.parents:
        return None
    return path if path.exists() else None
