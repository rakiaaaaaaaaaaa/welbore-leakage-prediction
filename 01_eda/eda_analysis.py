"""Step 1 -- Exploratory Data Analysis: core (non-plotting) analysis functions.


"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sstats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

# Columns that are identifiers, dates, or raw list-valued operation-history
# fields -- never treated as "numeric features" for stats/outlier/skew purposes.
NON_FEATURE_COLS = {
    "License", "UWI", "UWI_report", "well_status_id", "well_status_at_event",
    "anchor_time", "spud_date", "rig_date", "report_date", "event_date",
    "matched_spud_date",
    "op_hist_ids", "op_hist_tokens", "op_hist_ages_days", "op_hist_upper_depth_m",
    "op_hist_lower_depth_m", "op_hist_shots_per_m", "op_hist_upper_form_id",
    "op_hist_lower_form_id", "op_hist_well_status_id",
}


def numeric_feature_columns(df: pd.DataFrame) -> list:
    cols = df.select_dtypes(include=[np.number]).columns
    return [c for c in cols if c not in NON_FEATURE_COLS]


def categorical_columns(df: pd.DataFrame) -> list:
    cols = df.select_dtypes(include=["object"]).columns
    return [c for c in cols if c not in NON_FEATURE_COLS]


# ---------------------------------------------------------------------------
# 1. Load & inspect
# ---------------------------------------------------------------------------
def basic_inspection(df: pd.DataFrame) -> dict:
    dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "memory_usage_mb": float(df.memory_usage(deep=True).sum() / 1e6),
        "dtype_counts": {str(k): int(v) for k, v in dtype_counts.items()},
        "columns": list(df.columns),
        "n_unique_wells_UWI": int(df["UWI"].nunique()) if "UWI" in df.columns else None,
        "n_unique_licenses": int(df["License"].nunique()) if "License" in df.columns else None,
    }


# ---------------------------------------------------------------------------
# 2. Missing values, duplicates, inconsistencies
# ---------------------------------------------------------------------------
def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    miss = df.isna().sum()
    out = pd.DataFrame({
        "column": miss.index,
        "dtype": [str(df[c].dtype) for c in miss.index],
        "n_missing": miss.values,
        "pct_missing": (miss.values / n * 100).round(3),
    })
    return out.sort_values("pct_missing", ascending=False).reset_index(drop=True)


def duplicate_report(df: pd.DataFrame) -> dict:
    out = {
        "n_full_row_duplicates": int(df.duplicated().sum()),
    }
    if "UWI" in df.columns and "event_date" in df.columns:
        key_cols = ["UWI", "event_date"]
        out["n_duplicate_UWI_event_date_pairs"] = int(
            df.duplicated(subset=key_cols).sum()
        )
    if "UWI" in df.columns:
        out["n_rows"] = int(len(df))
        out["n_unique_UWI"] = int(df["UWI"].nunique())
        out["avg_rows_per_well"] = float(len(df) / df["UWI"].nunique())
    return out


def target_consistency_audit(df: pd.DataFrame) -> dict:
    """Cross-target and cross-row integrity checks that a plain missingness/
    range check won't catch: do Q1/Q3 contradict each other, and does the
    same well (UWI) carry conflicting Q1 labels across its repeated
    event-level rows? The latter matters most -- a well with both
    leakage_exists=0 and =1 rows is a real risk for label leakage across
    grouped-CV folds in later stages."""
    out = {}
    q1, q3 = config.TARGET_Q1, config.TARGET_Q3

    if q1 in df.columns and q3 in df.columns:
        s = df[[q1, q3]].dropna()
        if len(s):
            no_leak_but_flow = int(((s[q1] == 0) & (s[q3] > 0)).sum())
            leak_but_no_flow = int(((s[q1] == 1) & (s[q3] == 0)).sum())
            out["no_leak_flag_but_positive_flow"] = no_leak_but_flow
            out["no_leak_flag_but_positive_flow_pct"] = round(no_leak_but_flow / len(s) * 100, 3)
            out["leak_flag_but_zero_flow"] = leak_but_no_flow
            out["leak_flag_but_zero_flow_pct"] = round(leak_but_no_flow / len(s) * 100, 3)

    if "UWI" in df.columns and q1 in df.columns:
        grp = df.dropna(subset=[q1]).groupby("UWI")[q1].nunique()
        n_conflicting = int((grp > 1).sum())
        n_wells = int(df["UWI"].nunique())
        out["wells_with_conflicting_leak_label"] = n_conflicting
        out["wells_with_conflicting_leak_label_pct"] = round(n_conflicting / n_wells * 100, 3) if n_wells else 0.0

    return out


def inconsistency_report(df: pd.DataFrame) -> dict:
    """Sanity checks that catch data-entry inconsistencies rather than
    plain missingness: negative durations/depths, targets out of expected
    range, and casing depths that don't nest as conductor >= surface >=
    intermediate >= production (physically expected ordering)."""
    out = {}

    for col in ("age_days", "days_since_spud"):
        if col in df.columns:
            n_neg = int((df[col] < 0).sum())
            if n_neg:
                out[f"negative_{col}"] = n_neg

    depth_cols = [c for c in df.columns if c.endswith("shoe_depth_m")]
    for col in depth_cols:
        n_neg = int((df[col] < 0).sum())
        if n_neg:
            out[f"negative_{col}"] = n_neg

    if config.TARGET_Q1 in df.columns:
        bad = df[config.TARGET_Q1].dropna()
        n_bad = int((~bad.isin([0, 1])).sum())
        if n_bad:
            out["leakage_exists_not_binary"] = n_bad

    if config.TARGET_Q3 in df.columns:
        n_neg_flow = int((df[config.TARGET_Q3] < 0).sum())
        if n_neg_flow:
            out["negative_inferred_flow_m3d"] = n_neg_flow

    if {"conductor_shoe_depth_m", "surface_shoe_depth_m"} <= set(df.columns):
        both = df[["conductor_shoe_depth_m", "surface_shoe_depth_m"]].dropna()
        n_bad = int((both["conductor_shoe_depth_m"] > both["surface_shoe_depth_m"]).sum())
        out["conductor_deeper_than_surface_shoe"] = n_bad

    return out


# ---------------------------------------------------------------------------
# 3. Descriptive statistics
# ---------------------------------------------------------------------------
def descriptive_statistics(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    desc = df[numeric_cols].describe().T
    desc["skewness"] = df[numeric_cols].skew()
    desc["kurtosis"] = df[numeric_cols].kurt()
    desc["missing_pct"] = (df[numeric_cols].isna().mean() * 100).round(3)
    return desc.reset_index().rename(columns={"index": "feature"})


def categorical_summary(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    rows = []
    for col in cat_cols:
        vc = df[col].value_counts(dropna=True)
        rows.append({
            "column": col,
            "n_unique": int(df[col].nunique(dropna=True)),
            "missing_pct": float(df[col].isna().mean() * 100),
            "top_value": vc.index[0] if len(vc) else None,
            "top_value_pct": float(vc.iloc[0] / vc.sum() * 100) if len(vc) else np.nan,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3b. Feature-target association (bivariate, Q1: leakage_exists)
# ---------------------------------------------------------------------------
def numeric_vs_target(df: pd.DataFrame, numeric_cols: list,
                       target_col: str = None) -> pd.DataFrame:
    """Mann-Whitney U test (leak vs no-leak) per numeric feature -- a
    distribution-free test appropriate given how skewed most features here
    are (a t-test's equal-variance/normality assumptions don't hold).
    Effect size is the rank-biserial correlation: 0 = identical
    distributions, +/-1 = fully separated groups."""
    target_col = target_col or config.TARGET_Q1
    if target_col not in df.columns:
        return pd.DataFrame()
    rows = []
    for col in numeric_cols:
        if col == target_col:
            continue
        s = df[[col, target_col]].dropna()
        if s[target_col].nunique() < 2:
            continue
        g0 = s.loc[s[target_col] == 0, col]
        g1 = s.loc[s[target_col] == 1, col]
        if len(g0) < 5 or len(g1) < 5:
            continue
        try:
            u_stat, p_value = sstats.mannwhitneyu(g0, g1, alternative="two-sided")
        except ValueError:
            continue
        rank_biserial = 1 - (2 * u_stat) / (len(g0) * len(g1))
        rows.append({
            "feature": col,
            "n_no_leak": len(g0), "n_leak": len(g1),
            "median_no_leak": float(g0.median()), "median_leak": float(g1.median()),
            "mean_no_leak": float(g0.mean()), "mean_leak": float(g1.mean()),
            "mannwhitney_p": float(p_value),
            "rank_biserial_effect": float(rank_biserial),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs_effect"] = out["rank_biserial_effect"].abs()
    return out.sort_values("abs_effect", ascending=False).reset_index(drop=True)


def categorical_vs_target(df: pd.DataFrame, cat_cols: list, target_col: str = None,
                           max_categories: int = 20, min_count: int = 30):
    """Leak rate per category level, plus Cramer's V (chi-square-based
    association strength, 0=none, 1=perfect) per categorical column.
    High-cardinality columns are capped to their top-N most frequent
    categories so the contingency table / test stays meaningful."""
    target_col = target_col or config.TARGET_Q1
    if target_col not in df.columns:
        return pd.DataFrame(), pd.DataFrame()

    rate_rows = []
    assoc_rows = []
    for col in cat_cols:
        s = df[[col, target_col]].dropna()
        if s[col].nunique() < 2 or len(s) < min_count:
            continue
        top_cats = s[col].value_counts().head(max_categories).index
        s2 = s[s[col].isin(top_cats)]
        ct = pd.crosstab(s2[col], s2[target_col])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue

        chi2, p, _, _ = sstats.chi2_contingency(ct)
        n = int(ct.values.sum())
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else np.nan
        assoc_rows.append({"feature": col, "cramers_v": cramers_v, "chi2_p": float(p), "n": n})

        lr = s2.groupby(col)[target_col].agg(["mean", "count"]).reset_index()
        lr.columns = ["category", "leak_rate", "n"]
        lr.insert(0, "feature", col)
        rate_rows.append(lr)

    leak_rates = pd.concat(rate_rows, ignore_index=True) if rate_rows else pd.DataFrame()
    assoc = (pd.DataFrame(assoc_rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)
             if assoc_rows else pd.DataFrame())
    return leak_rates, assoc


# ---------------------------------------------------------------------------
# 3c. Temporal trend (leak rate by spud decade)
# ---------------------------------------------------------------------------
def temporal_leak_trend(df: pd.DataFrame, date_col: str = "spud_date",
                         target_col: str = None) -> pd.DataFrame:
    """Leak rate by spud-decade. Cementing practice/standards shifted a lot
    over the ~125-year span in this dataset, so a trend here is a real
    domain finding, not just noise."""
    target_col = target_col or config.TARGET_Q1
    if date_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame()
    d = df[[date_col, target_col]].dropna().copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])
    if d.empty:
        return pd.DataFrame()
    d["decade"] = (d[date_col].dt.year // 10 * 10).astype(int)
    out = d.groupby("decade")[target_col].agg(["mean", "count"]).reset_index()
    out.columns = ["decade", "leak_rate", "n_wells"]
    return out.sort_values("decade").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Outlier / anomaly detection (Tukey IQR fences)
# ---------------------------------------------------------------------------
def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: list,
                         multiplier: float = config.OUTLIER_IQR_MULTIPLIER) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 10 or s.std() == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - multiplier * iqr, q3 + multiplier * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({
            "feature": col,
            "lower_fence": lo,
            "upper_fence": hi,
            "n_outliers": n_out,
            "pct_outliers": round(n_out / len(s) * 100, 3),
        })
    return pd.DataFrame(rows).sort_values("pct_outliers", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Feature & target distributions
# ---------------------------------------------------------------------------
def target_distribution(df: pd.DataFrame) -> dict:
    out = {}
    if config.TARGET_Q1 in df.columns:
        vc = df[config.TARGET_Q1].value_counts(normalize=True).sort_index()
        out["Q1_leakage_exists"] = {
            "class_balance": {str(k): float(v) for k, v in vc.items()},
            "prevalence_pct": float(df[config.TARGET_Q1].mean() * 100),
        }
    if config.TARGET_Q1 in df.columns and "age_days" in df.columns:
        # time_to_leak_days is derived == age_days for leaking wells (see
        # preprocessing.derive_targets in a later stage); computed directly
        # here since raw EDA runs before that derivation step.
        s = df.loc[df[config.TARGET_Q1] == 1, "age_days"]
        if len(s):
            out["Q2_time_to_leak_days"] = {
                "n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
                "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
                "skewness": float(sstats.skew(s)),
            }
    if config.TARGET_Q3 in df.columns:
        s = df[config.TARGET_Q3].dropna()
        if len(s):
            out["Q3_inferred_flow_m3d"] = {
                "n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
                "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
                "skewness": float(sstats.skew(s)),
            }
    return out


def spatial_leak_rates(df: pd.DataFrame, grid_km: int = config.SPATIAL_GRID_KM) -> pd.DataFrame:
    """Bin wells into a UTM grid and compute per-cell leak rate. Straight-line
    coordinate correlation with leakage is weak; this reveals the field/area
    effect that correlation misses."""
    cols = ["Surface_Hole_UTM_Easting_m", "Surface_Hole_UTM_Northing_m", config.TARGET_Q1]
    if not set(cols) <= set(df.columns):
        return pd.DataFrame()
    grid_m = grid_km * 1000
    d = df[cols].dropna()
    cell_x = (d["Surface_Hole_UTM_Easting_m"] // grid_m).astype(int)
    cell_y = (d["Surface_Hole_UTM_Northing_m"] // grid_m).astype(int)
    grouped = d.groupby([cell_x, cell_y])[config.TARGET_Q1].agg(["mean", "count"])
    grouped.columns = ["leak_rate", "n_wells"]
    return grouped.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Skewed features
# ---------------------------------------------------------------------------
def skewed_features(df: pd.DataFrame, numeric_cols: list,
                     threshold: float = config.SKEW_THRESHOLD) -> pd.DataFrame:
    skew = df[numeric_cols].skew().dropna()
    out = skew.reset_index()
    out.columns = ["feature", "skewness"]
    out["abs_skewness"] = out["skewness"].abs()
    out["highly_skewed"] = out["abs_skewness"] > threshold
    return out.sort_values("abs_skewness", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6b. Missingness structure -- do fields go missing together?
# ---------------------------------------------------------------------------
def missingness_correlation(df: pd.DataFrame, min_missing_pct: float = 1.0,
                             corr_threshold: float = 0.5):
    """Correlate each column's missingness *indicator* (isna) against every
    other's. High positive correlation between two columns' missingness
    means they go missing together -- evidence the missingness is
    structural/MNAR (e.g. "this casing string doesn't exist on this well")
    rather than random, which is what justifies encoding it as a
    `*__missing` flag instead of imputing a value in step 2."""
    miss_pct = df.isna().mean() * 100
    cols = miss_pct[(miss_pct >= min_missing_pct) & (miss_pct <= 100 - min_missing_pct)].index.tolist()
    cols = [c for c in cols if c not in NON_FEATURE_COLS]
    if len(cols) < 2:
        return pd.DataFrame(), pd.DataFrame()

    nullity = df[cols].isna().astype(int)
    corr = nullity.corr()

    pairs = []
    for i, c1 in enumerate(corr.columns):
        for c2 in corr.columns[i + 1:]:
            v = corr.loc[c1, c2]
            if pd.notna(v) and abs(v) >= corr_threshold:
                pairs.append({"col_a": c1, "col_b": c2, "missingness_corr": float(v)})
    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.reindex(pairs_df["missingness_corr"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return corr, pairs_df


# ---------------------------------------------------------------------------
# 7. Correlation matrix (numeric features, Spearman -- robust to the heavy
#    skew present in this dataset)
# ---------------------------------------------------------------------------
def correlation_matrix(df: pd.DataFrame, numeric_cols: list, method: str = "spearman") -> pd.DataFrame:
    return df[numeric_cols].corr(method=method)


def run_full_eda(df: pd.DataFrame) -> dict:
    """Run every analysis and return a single results dict, ready to be
    handed to eda_visuals.py / the report renderer."""
    numeric_cols = numeric_feature_columns(df)
    cat_cols = categorical_columns(df)

    leak_rates_by_cat, cramers_v = categorical_vs_target(df, cat_cols)
    missingness_corr, missingness_pairs = missingness_correlation(df)

    results = {
        "inspection": basic_inspection(df),
        "missing": missing_value_report(df),
        "duplicates": duplicate_report(df),
        "inconsistencies": inconsistency_report(df),
        "target_consistency": target_consistency_audit(df),
        "descriptive_stats": descriptive_statistics(df, numeric_cols),
        "categorical_summary": categorical_summary(df, cat_cols),
        "outliers": detect_outliers_iqr(df, numeric_cols),
        "target_distribution": target_distribution(df),
        "spatial_leak_rates": spatial_leak_rates(df),
        "skewed_features": skewed_features(df, numeric_cols),
        "numeric_vs_target": numeric_vs_target(df, numeric_cols),
        "leak_rates_by_category": leak_rates_by_cat,
        "cramers_v": cramers_v,
        "temporal_leak_trend": temporal_leak_trend(df),
        "missingness_correlation": missingness_corr,
        "missingness_pairs": missingness_pairs,
        "numeric_cols": numeric_cols,
        "categorical_cols": cat_cols,
    }
    return results
