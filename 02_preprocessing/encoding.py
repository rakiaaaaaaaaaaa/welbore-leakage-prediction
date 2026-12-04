"""Encoding categorical variables (proposition.txt section 2).

Only two kinds of categorical information survive redundancy removal as
genuine candidate features:

- `*_dominant_cement_type` (5 casing strings, ~8-10 nominal categories each,
  e.g. "class g", "poz", "light weight") -- one-hot encoded. Structural
  absence (well never had that string) is already captured by the
  `*__missing` flag from the missingness stage, so NaN here is filled with
  an explicit "no_cement_record" category rather than dropped.

`well_status_at_event` (raw text, e.g. "ABANDONED GAS ZONE") is **not**
one-hot encoded -- 154 free-text categories would add 154 sparse columns that
mostly duplicate `well_status_id` below. The raw text column is still dropped
(matching the original pipeline's `ID_COLUMNS` exclusion in
`../src/feature_selection.py`), but one scalar summary of it is kept first:
`well_status_at_event_freq`, the share of rows carrying that status. That is
frequency encoding, not label information -- it says how common/rare the
well's operational status is, which `well_status_id` (an arbitrary integer
code, unordered) cannot express, and it costs one column instead of 154.
Counts are taken over the whole dataset rather than per-fold: the statistic
depends only on the feature's own distribution, never on the target, so the
information it carries across a split is the category's population
prevalence, not anything about held-out labels.

`well_status_id` (the same status as a numeric code) is **kept** as a
candidate feature: it's the well's operational status as of the reporting
event -- known at prediction time, not derived from the leak label itself
(checked directly: every status category contains both leaking and
non-leaking wells, e.g. "PUMPING OIL" splits ~75%/25%). The original study
kept this column too and it ranked #4 by Q1 permutation importance. It goes
through the same near-dup/VIF pruning as every other numeric candidate in
`feature_selection.py`, so it only survives to the final feature set if it's
not redundant.
"""

import pandas as pd

CEMENT_TYPE_COLUMNS = [f"{s}_dominant_cement_type" for s in
                        ("conductor", "intermediate", "liner", "production", "surface")]

LEAKAGE_RISK_COLUMNS = ["well_status_at_event"]

FREQUENCY_ENCODED_COLUMNS = ["well_status_at_event"]


def one_hot_encode_cement_types(df: pd.DataFrame) -> tuple:
    """Returns (df_encoded, encoding_report)."""
    df = df.copy()
    report = {}
    for col in CEMENT_TYPE_COLUMNS:
        if col not in df.columns:
            continue
        n_missing = int(df[col].isna().sum())
        filled = df[col].fillna("no_cement_record").astype(str).str.strip().str.lower()
        dummies = pd.get_dummies(filled, prefix=col, dtype=int)
        report[col] = {"n_categories": int(filled.nunique()), "n_filled_missing": n_missing,
                        "encoded_columns": list(dummies.columns)}
        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
    return df, report


def frequency_encode(df: pd.DataFrame) -> tuple:
    """Replace each high-cardinality text column with `<col>_freq`: the
    proportion of rows sharing that value. NaN stays NaN (no recorded status
    is not a rare status)."""
    df = df.copy()
    report = {}
    for col in FREQUENCY_ENCODED_COLUMNS:
        if col not in df.columns:
            continue
        normalized = df[col].astype("string").str.strip().str.lower()
        freq = normalized.map(normalized.value_counts(normalize=True, dropna=True))
        # Plain float64, not the nullable Float64 the StringDtype map yields:
        # downstream VIF/correlation work goes through numpy, which cannot
        # take pd.NA, and select_dtypes(np.number) must see it as a candidate.
        df[f"{col}_freq"] = pd.to_numeric(freq, errors="coerce").astype("float64")
        report[col] = {
            "n_categories": int(normalized.nunique(dropna=True)),
            "n_missing": int(normalized.isna().sum()),
            "encoded_column": f"{col}_freq",
        }
    return df, report


def drop_leakage_risk_columns(df: pd.DataFrame) -> tuple:
    present = [c for c in LEAKAGE_RISK_COLUMNS if c in df.columns]
    return df.drop(columns=present), present


def run_encoding(df: pd.DataFrame) -> tuple:
    report = {}
    df, cement_report = one_hot_encode_cement_types(df)
    report["cement_type_encoding"] = cement_report
    # Frequency-encode before dropping the raw text column it is derived from.
    df, freq_report = frequency_encode(df)
    report["frequency_encoding"] = freq_report
    df, dropped = drop_leakage_risk_columns(df)
    report["dropped_leakage_risk_columns"] = dropped
    return df, report