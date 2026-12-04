"""Feature selection and multicollinearity analysis.

Reused unchanged in method from `../src/feature_selection.py`:
  1. explicit redundancy removal (domain reasoning)
  2. near-duplicate detection (|Spearman r| >= 0.95)
  3. variance inflation factor pruning (VIF >= 10)

Run *after* encoding, so the one-hot cement-type columns are already numeric
0/1 and participate in candidate selection like any other feature.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

ID_COLUMNS = ["UWI", "UWI_report", "License_Number", "well_status_at_event"]

RAW_DATE_COLUMNS = ["anchor_time", "spud_date", "rig_date", "report_date", "event_date", "matched_spud_date"]

RAW_LIST_COLUMNS = [
    "op_hist_ids", "op_hist_tokens", "op_hist_ages_days", "op_hist_upper_depth_m",
    "op_hist_lower_depth_m", "op_hist_shots_per_m", "op_hist_upper_form_id",
    "op_hist_lower_form_id", "op_hist_well_status_id",
]

LATLONG_COLUMNS = ["Bottom_Hole_Latitude", "Bottom_Hole_Longitude", "Surface_Hole_Latitude", "Surface_Hole_Longitude"]

DLS_COLUMNS = [
    "Bottom_Hole_Bounds_N_S_Direction", "Bottom_Hole_Bounds_N_S_Distance_m",
    "Bottom_Hole_Metes_E_W_Direction", "Bottom_Hole_Metes_E_W_Distance_m",
    "Surface_Hole_Bounds_N_S_Direction", "Surface_Hole_Bounds_N_S_Distance_m",
    "Surface_Hole_Metes_E_W_Direction", "Surface_Hole_Metes_E_W_Distance_m",
]

UTM_ZONE_COLUMNS = ["Bottom_Hole_UTM_Zone", "Surface_Hole_UTM_Zone"]

# Bottom-hole absolute UTM is retained only as horizontal_displacement_m.
BOTTOM_HOLE_ABS_UTM = ["Bottom_Hole_UTM_Easting_m", "Bottom_Hole_UTM_Northing_m"]

DUPLICATE_AGE_COLUMNS = ["days_since_spud"]

TARGET_COLUMNS = [config.TARGET_Q1, config.TARGET_Q2, config.TARGET_Q3]


def explicit_redundancy_removal(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = (DUPLICATE_AGE_COLUMNS + LATLONG_COLUMNS + DLS_COLUMNS + UTM_ZONE_COLUMNS
                 + RAW_DATE_COLUMNS + BOTTOM_HOLE_ABS_UTM)
    drop_cols = [c for c in drop_cols if c in df.columns]
    return df.drop(columns=drop_cols)


def get_candidate_feature_columns(df: pd.DataFrame) -> list:
    exclude = set(ID_COLUMNS + RAW_DATE_COLUMNS + RAW_LIST_COLUMNS + LATLONG_COLUMNS
                  + DLS_COLUMNS + UTM_ZONE_COLUMNS + [config.GROUP_COL] + TARGET_COLUMNS)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return [c for c in numeric_cols if c not in exclude]


def drop_degenerate_features(df: pd.DataFrame, cols: list) -> tuple:
    """Drop candidate columns with zero non-null values or zero variance --
    e.g. an entirely-missing numeric column (all-NaN reads as float64, so it
    passes the dtype check in get_candidate_feature_columns but carries no
    signal and would otherwise silently survive VIF pruning, since VIF's own
    internal std>0 filter excludes it from *that* computation without ever
    marking it for removal from the candidate list)."""
    kept, dropped = [], []
    for c in cols:
        s = df[c]
        if s.notna().sum() == 0 or s.std(skipna=True) in (0, None) or pd.isna(s.std(skipna=True)):
            dropped.append(c)
        else:
            kept.append(c)
    return kept, dropped


def near_duplicate_detection(df: pd.DataFrame, candidate_cols: list,
                              target_col: str = config.TARGET_Q1,
                              threshold: float = config.NEAR_DUP_SPEARMAN_THRESHOLD,
                              sample_n: int = 100_000):
    data = df[candidate_cols + [target_col]]
    if len(data) > sample_n:
        data = data.sample(sample_n, random_state=config.RANDOM_STATE)

    corr = data.corr(method="spearman")
    target_corr = corr[target_col].abs()

    pairs = []
    drop_candidates = set()
    keep_winners = set()

    for a, b in itertools.combinations(candidate_cols, 2):
        r = corr.loc[a, b]
        if pd.isna(r) or abs(r) < threshold:
            continue
        ca, cb = target_corr.get(a, 0.0), target_corr.get(b, 0.0)
        ca = 0.0 if pd.isna(ca) else ca
        cb = 0.0 if pd.isna(cb) else cb
        keeper, dropped = (a, b) if ca >= cb else (b, a)
        pairs.append({"kept": keeper, "dropped": dropped, "abs_spearman_r": abs(r)})
        drop_candidates.add(dropped)
        keep_winners.add(keeper)

    final_drop = drop_candidates - keep_winners
    kept = [c for c in candidate_cols if c not in final_drop]
    return kept, sorted(final_drop), pd.DataFrame(pairs)


def compute_vif(df: pd.DataFrame, cols: list, sample_n: int = 50_000) -> pd.Series:
    """VIF via correlation-matrix inverse (equivalent to, far cheaper than,
    per-column OLS). Pseudo-inverse used since collinear missingness/one-hot
    flags can make the exact correlation matrix singular."""
    data = df[cols].copy()
    if len(data) > sample_n:
        data = data.sample(sample_n, random_state=config.RANDOM_STATE)
    data = data.fillna(data.median(numeric_only=True))
    data = data.loc[:, data.std(numeric_only=True) > 0]

    corr = data.corr().values
    vif_values = np.diag(np.linalg.pinv(corr))
    return pd.Series(vif_values, index=data.columns).sort_values(ascending=False)


def prune_by_vif(df: pd.DataFrame, cols: list, threshold: float = config.VIF_THRESHOLD, sample_n: int = 50_000):
    remaining = list(cols)
    history = []
    while len(remaining) > 1:
        vif = compute_vif(df, remaining, sample_n=sample_n)
        worst_col, worst_val = vif.index[0], vif.iloc[0]
        history.append({"dropped": worst_col, "vif": worst_val, "n_remaining_before": len(remaining)})
        if not np.isfinite(worst_val) or worst_val >= threshold:
            remaining.remove(worst_col)
        else:
            break
    final_vif = compute_vif(df, remaining, sample_n=sample_n)
    return remaining, pd.DataFrame(history), final_vif


def run_feature_selection(df: pd.DataFrame) -> dict:
    df_clean = explicit_redundancy_removal(df)
    candidates = get_candidate_feature_columns(df_clean)
    candidates, dropped_degenerate = drop_degenerate_features(df_clean, candidates)

    kept_dup, dropped_dup, dup_pairs = near_duplicate_detection(df_clean, candidates)
    final_features, vif_history, final_vif = prune_by_vif(df_clean, kept_dup)

    return {
        "df_clean": df_clean,
        "candidate_features": candidates,
        "dropped_degenerate": dropped_degenerate,
        "near_dup_pairs": dup_pairs,
        "dropped_near_dup": dropped_dup,
        "kept_after_near_dup": kept_dup,
        "vif_history": vif_history,
        "final_vif": final_vif,
        "final_features": final_features,
    }