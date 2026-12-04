"""Data cleaning: duplicate removal + fixing the inconsistencies step 1 (EDA)
flagged, lifecycle-token stripping, and target derivation.

Every function returns (df, report_dict) so run_preprocessing.py can log
exactly what was changed and why -- nothing is silently dropped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

PARALLEL_OP_HIST_COLS = [
    "op_hist_ids",
    "op_hist_ages_days",
    "op_hist_upper_depth_m",
    "op_hist_lower_depth_m",
    "op_hist_shots_per_m",
    "op_hist_upper_form_id",
    "op_hist_lower_form_id",
    "op_hist_well_status_id",
]


def remove_duplicates(df: pd.DataFrame) -> tuple:
    report = {}
    n0 = len(df)
    # op_hist_* columns hold parsed Python lists (unhashable), so the
    # full-row duplicate check is scoped to the hashable (non-list) columns.
    hashable_cols = [c for c in df.columns if c not in PARALLEL_OP_HIST_COLS + ["op_hist_tokens"]]
    df = df.drop_duplicates(subset=hashable_cols)
    report["full_row_duplicates_dropped"] = n0 - len(df)

    if {"UWI", "event_date"} <= set(df.columns):
        n1 = len(df)
        df = df.drop_duplicates(subset=["UWI", "event_date"], keep="first")
        report["uwi_event_date_duplicates_dropped"] = n1 - len(df)

    return df.reset_index(drop=True), report


def fix_inconsistencies(df: pd.DataFrame) -> tuple:
    """Fix the two structural inconsistencies found in step 1 EDA:

    - `age_days` < 0 (18 rows in the full dataset): physically impossible
      (a well can't have negative age), and too few rows to be a systematic
      export-format issue worth reverse-engineering -- dropped.
    - `conductor_shoe_depth_m` > `surface_shoe_depth_m` (12 rows): the
      conductor string is the shallowest by construction, so a deeper
      conductor shoe than surface shoe means one of the two depth values was
      mis-recorded. Neither can be trusted, so both are nulled (the
      `*__missing` indicator added in the next stage then correctly marks
      them as unknown rather than propagating a wrong number).
    """
    report = {}
    n0 = len(df)

    if "age_days" in df.columns:
        bad = df["age_days"] < 0
        report["negative_age_days_dropped"] = int(bad.sum())
        df = df.loc[~bad].copy()

    if {"conductor_shoe_depth_m", "surface_shoe_depth_m"} <= set(df.columns):
        bad = df["conductor_shoe_depth_m"] > df["surface_shoe_depth_m"]
        report["conductor_deeper_than_surface_nulled"] = int(bad.sum())
        df.loc[bad, ["conductor_shoe_depth_m", "surface_shoe_depth_m"]] = np.nan

    report["rows_before"] = n0
    report["rows_after"] = len(df)
    return df.reset_index(drop=True), report


def remove_lifecycle_tokens(tokens, *parallel_lists):
    keep_idx = [i for i, t in enumerate(tokens) if t not in config.LIFECYCLE_TOKENS]
    cleaned_tokens = [tokens[i] for i in keep_idx]
    cleaned_parallel = []
    for lst in parallel_lists:
        if len(lst) == len(tokens):
            cleaned_parallel.append([lst[i] for i in keep_idx])
        else:
            cleaned_parallel.append(lst)
    return (cleaned_tokens, *cleaned_parallel)


def strip_lifecycle_tokens(df: pd.DataFrame) -> pd.DataFrame:
    if "op_hist_tokens" not in df.columns:
        return df
    df = df.copy()
    parallel_cols = [c for c in PARALLEL_OP_HIST_COLS if c in df.columns]

    def _clean(row):
        tokens = row["op_hist_tokens"]
        parallel_vals = [row[c] for c in parallel_cols]
        return remove_lifecycle_tokens(tokens, *parallel_vals)

    results = df.apply(_clean, axis=1)
    df["op_hist_tokens"] = results.apply(lambda r: r[0])
    for i, c in enumerate(parallel_cols):
        df[c] = results.apply(lambda r: r[i + 1])
    return df


def audit_target_consistency(df: pd.DataFrame) -> dict:
    """Read-only audit, no rows dropped/mutated. Step 1 EDA (section 3) found
    7.32% of wells carry conflicting `leakage_exists` across their repeated
    event rows -- expected for a well transitioning from non-leaking to
    leaking over time, not a data error. Logged here (rather than silently
    assumed) as the concrete justification for why grouped CV in step 3 must
    split by well/License, never by row: a row-level split could put a well's
    pre-leak and post-leak rows in different folds and leak label information
    across the split."""
    out = {}
    q1, q3 = config.TARGET_Q1, config.TARGET_Q3

    if q1 in df.columns and q3 in df.columns:
        s = df[[q1, q3]].dropna()
        if len(s):
            out["no_leak_flag_but_positive_flow_pct"] = round(
                float(((s[q1] == 0) & (s[q3] > 0)).mean() * 100), 3)
            out["leak_flag_but_zero_flow_pct"] = round(
                float(((s[q1] == 1) & (s[q3] == 0)).mean() * 100), 3)

    if "UWI" in df.columns and q1 in df.columns:
        grp = df.dropna(subset=[q1]).groupby("UWI")[q1].nunique()
        n_wells = int(df["UWI"].nunique())
        out["wells_with_conflicting_leak_label_pct"] = round(
            float((grp > 1).sum() / n_wells * 100), 3) if n_wells else 0.0

    return out


def derive_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Q2's target: time_to_leak_days = age_days for leaking wells, NaN
    otherwise (never trained/evaluated on non-leaking rows)."""
    df = df.copy()
    df[config.TARGET_Q2] = np.where(df[config.TARGET_Q1] == 1, df["age_days"], np.nan)
    return df


def run_cleaning(df: pd.DataFrame) -> tuple:
    report = {}
    df, dup_report = remove_duplicates(df)
    report["duplicates"] = dup_report
    df, incon_report = fix_inconsistencies(df)
    report["inconsistencies"] = incon_report
    report["target_consistency"] = audit_target_consistency(df)
    df = strip_lifecycle_tokens(df)
    df = derive_targets(df)
    return df, report