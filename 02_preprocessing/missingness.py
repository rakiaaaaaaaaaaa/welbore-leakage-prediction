"""Missing-value strategy: structural-missingness indicator flags.

Casing/cement fields are missing *because a well never had that string*
(structural, not random), so "this field is absent" is itself a usable
signal -- encoded as an explicit binary flag rather than imputed away.
Gradient-boosting models then receive the numeric column with NaN intact
(they split on missingness natively); linear/RF baselines impute inside
their own CV pipeline in the modeling stage, never globally here, to avoid
leakage. Confirmed by step 1 EDA's missingness-correlation check (many of
these columns go missing together, evidence it's structural rather than
random).

`shut_in_pressure_kpa` (added after the original study) gets the same
treatment: ~30% missing because not every well has a recorded shut-in
pressure test, not because of a random sensor gap.
"""

import pandas as pd

CASING_CEMENT_PREFIXES = ("conductor_", "intermediate_", "liner_", "production_", "surface_")
CASING_CEMENT_SUFFIXES = (
    "shoe_depth_m", "outside_diameter_mm", "casing_record_count",
    "cement_amount_m3_equiv", "cement_types", "dominant_cement_type",
)

EXTRA_STRUCTURAL_MISSING_COLUMNS = ("shut_in_pressure_kpa",)


def get_casing_cement_columns(df: pd.DataFrame) -> list:
    cols = []
    for prefix in CASING_CEMENT_PREFIXES:
        for suffix in CASING_CEMENT_SUFFIXES:
            col = f"{prefix}{suffix}"
            if col in df.columns:
                cols.append(col)
    return cols


def add_missingness_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = get_casing_cement_columns(df) + [c for c in EXTRA_STRUCTURAL_MISSING_COLUMNS if c in df.columns]
    for col in cols:
        if df[col].isna().any():
            df[f"{col}__missing"] = df[col].isna().astype(int)
    return df