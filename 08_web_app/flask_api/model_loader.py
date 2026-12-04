"""Loads every model + supporting artifact the API serves, once, at process
startup, and caches them in module-level globals -- avoids re-reading the
510k-row CSV or re-deserializing torch weights on every request.

Serves BOTH families:
  - classical: step 3's best-per-task sklearn/LightGBM models (q1/q2/q3,
    each with its own feature list)
  - deep: step 4's multi-task WellLeakageMTL (single shared model producing
    q1/q2/q3 predictions together) -- the LSTM variant, the better of the
    two on Q3 (see config.DEEP_VARIANT)
"""

from __future__ import annotations

import sys
import threading

import joblib
import numpy as np
import pandas as pd
import torch

import config as cfg

sys.path.insert(0, str(cfg.PROJECT_ROOT / "04_deep_learning"))
from model_architecture import WellLeakageMTL  # noqa: E402
import losses as deep_losses  # noqa: E402
import data_prep as deep_data_prep  # noqa: E402

_lock = threading.Lock()
_resources = None


class Resources:
    def __init__(self):
        # ---- classical ----
        self.classical_models = {}
        self.classical_features = {}
        for task in ("q1", "q2", "q3"):
            self.classical_models[task] = joblib.load(cfg.CLASSICAL_DIR / "models" / f"{task}_best_model.joblib")
            self.classical_features[task] = joblib.load(cfg.CLASSICAL_DIR / "models" / f"{task}_features.joblib")
        marker = cfg.CLASSICAL_DIR / "models" / "q3_best_model_transform.txt"
        self.q3_log_scale = marker.exists() and marker.read_text().strip() == "expm1"

        # ---- deep (single best variant) ----
        artifacts = joblib.load(cfg.DEEP_DIR / "models" / f"{cfg.DEEP_VARIANT}_artifacts.joblib")
        self.deep_vocab = artifacts["vocab"]
        self.deep_tab_scaler = artifacts["tab_scaler"]
        self.deep_age_scaler = artifacts["age_scaler"]
        self.deep_bin_edges = artifacts["bin_edges"]
        self.deep_tabular_features = artifacts["tabular_features"]

        self.deep_model = WellLeakageMTL(
            n_tabular_features=len(self.deep_tabular_features),
            vocab_size=len(self.deep_vocab),
            seq_encoder=cfg.DEEP_VARIANT,
            n_survival_bins=len(self.deep_bin_edges) - 1,
        )
        state = torch.load(cfg.DEEP_DIR / "models" / f"{cfg.DEEP_VARIANT}_state_dict.pt", map_location="cpu")
        self.deep_model.load_state_dict(state)
        self.deep_model.eval()

        # Operation tokens a user can pick from the optional history section
        # -- every real vocab entry except the reserved PAD/UNK slots.
        self.op_tokens = sorted(t for t, idx in self.deep_vocab.items() if idx > 1)

        # ---- shared reference data (medians/modes for auto-generated forms) ----
        df = pd.read_csv(cfg.MODEL_READY_CSV)
        self.medians = df.median(numeric_only=True)
        self.n_rows = len(df)
        self.leak_rate = float(df[cfg.TARGET_Q1].mean())

        # Most common category per one-hot cement group, reconstructed by
        # finding which dummy column is 1 in each row -- used as the default
        # selection for that group's dropdown in auto-generated forms.
        self.cement_modes = {}
        for base in cfg.CEMENT_TYPE_BASES:
            group_cols = [c for c in df.columns if c.startswith(base + "_") and not c.endswith("__missing")]
            if not group_cols:
                continue
            counts = df[group_cols].sum(axis=0)
            top_col = counts.idxmax()
            self.cement_modes[base] = top_col[len(base) + 1:]
        del df


def get_resources() -> Resources:
    global _resources
    if _resources is None:
        with _lock:
            if _resources is None:
                _resources = Resources()
    return _resources
