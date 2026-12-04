"""Raw data ingestion: header normalisation and list-column parsing.

Carried over from the original pipeline (`../1/src/data_loading.py`) unchanged
in behaviour: the regulatory export merges an event-level table with a
license-level lookup table, so a handful of columns (e.g. "Bottom Hole
Latitude") are re-exported twice under different naming conventions.
Normalising headers to a single convention collapses these into duplicates,
which we resolve by keeping the first occurrence.
"""

import ast
import re

import numpy as np
import pandas as pd

from . import config

LIST_COLUMNS = [
    "op_hist_ids",
    "op_hist_tokens",
    "op_hist_ages_days",
    "op_hist_upper_depth_m",
    "op_hist_lower_depth_m",
    "op_hist_shots_per_m",
    "op_hist_upper_form_id",
    "op_hist_lower_form_id",
    "op_hist_well_status_id",
]


def normalize_column_name(col: str) -> str:
    """Canonicalise a column name: spaces, parentheses, slashes -> underscores."""
    col = col.replace("(", "").replace(")", "")
    col = re.sub(r"[\s/]+", "_", col.strip())
    col = re.sub(r"_+", "_", col).strip("_")
    return col


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to canonical form, dropping resulting duplicates
    (keeping the first occurrence)."""
    new_cols = [normalize_column_name(c) for c in df.columns]
    seen = set()
    keep_mask = []
    for c in new_cols:
        if c in seen:
            keep_mask.append(False)
        else:
            seen.add(c)
            keep_mask.append(True)
    df = df.loc[:, keep_mask].copy()
    df.columns = [c for c, keep in zip(new_cols, keep_mask) if keep]
    return df


def parse_list(value):
    """Parse a stringified Python list (or an already-parsed list, or NaN).

    Handles: bare lists (when pandas already gives us a list, e.g. after a
    prior parse), stringified lists (`"[1, 2, 3]"`), and missing values.
    Returns a plain Python list (empty list for missing/unparseable values).
    """
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "nan":
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return []
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return []
    return []


def load_raw_data(path=None, nrows=None, parse_lists: bool = True) -> pd.DataFrame:
    """Load the raw CSV and normalise headers.

    `parse_lists=False` skips the (relatively expensive) op_hist_* list
    parsing, which EDA on scalar columns doesn't need.
    """
    path = path or config.DATA_PATH
    df = pd.read_csv(path, nrows=nrows, low_memory=False)
    df = normalize_headers(df)

    if parse_lists:
        for col in LIST_COLUMNS:
            if col in df.columns:
                df[col] = df[col].apply(parse_list)

    return df
