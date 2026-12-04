"""Feature engineering: cement thickness physics, location, temporal, operation
history.

Cement thickness / horizontal displacement / operation-history blocks are
carried over from `../src/features.py` -- see that module's docstrings for
the physics/domain reasoning behind each. Four feature groups are added on
top of the raw columns:
  1. Annular cement thickness per casing string (physics formula)
  2. Horizontal displacement (surface -> bottom hole)
  3. Spud decade (new -- see below)
  4. Seventeen operation-history counts/timings from the op_hist_* token lists
     (fourteen intervention counts/timings + three well-status-trajectory
     features derived from the parallel `op_hist_well_status_id` list)

`spud_decade` is new: step 1 EDA (section 7) found leak rate swings from
3.3% to 41.7% across spud decades (1900s-2020s) -- cementing practice and
regulatory standards changed materially over that span. `age_days` alone
captures how long a well has existed, not which construction era it belongs
to, so the decade is encoded as its own ordinal feature rather than assuming
tree splits on `age_days`/`spud_date` will recover it.

The three `op_hist_*_status*` features are new too: `well_status_id` is only
the well's status *as of the reporting event* -- a single snapshot. The
parallel `op_hist_well_status_id` list carries the status the well was in at
each historical operation, so it says how *volatile* that status has been
(a well cycled repeatedly between statuses is a different risk profile from
one that has sat in the same status since spud) and what status the well was
last actually worked in. Both are known at prediction time -- they describe
operational history, not the leak label.
"""

from collections import Counter

import numpy as np
import pandas as pd

CASING_STRINGS = ("conductor", "intermediate", "liner", "production", "surface")

PERF_SUBSTRINGS = ("JET", "BULLET", "PERF", "SLOT")
ACID_SUBSTRINGS = ("ACID",)
CEMENT_SQUEEZE_SUBSTRINGS = ("CEMSQ",)
FRAC_SUBSTRINGS = ("FRAC",)
PLUG_PACKER_SUBSTRINGS = ("PACKER", "PLG", "BRPLG", "CEMBRP", "CEMPLG")

OP_HIST_FEATURE_NAMES = [
    "n_operations", "n_op_acid", "n_op_perf", "n_op_squeeze", "n_op_frac",
    "n_op_plug_packer", "n_op_other", "n_unique_op_types", "max_repeat_count",
    "has_repeated_ops", "total_perf_shots", "op_timespan_days",
    "last_op_age_days", "op_depth_range_m",
    "op_hist_n_unique_statuses", "op_hist_n_status_changes", "op_hist_last_status_id",
]


def _token_matches(token: str, substrings) -> bool:
    return any(s in token for s in substrings)


def add_cement_thickness_features(df: pd.DataFrame) -> pd.DataFrame:
    """r_outer = sqrt(V / (pi*L) + r_OD^2); t_cem = r_outer - r_OD [mm].
    No string has an explicit cement_length_m, so L falls back to shoe depth."""
    df = df.copy()
    for string in CASING_STRINGS:
        vol_col, od_col, shoe_col = (f"{string}_cement_amount_m3_equiv",
                                      f"{string}_outside_diameter_mm", f"{string}_shoe_depth_m")
        out_col = f"{string}_cem_thickness_calc_mm"
        if not all(c in df.columns for c in (vol_col, od_col, shoe_col)):
            continue
        V = df[vol_col].astype(float)
        r_od_m = (df[od_col].astype(float) / 1000.0) / 2.0
        L = df[shoe_col].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_outer_m = np.sqrt(V / (np.pi * L) + r_od_m**2)
        t_cem_mm = (r_outer_m - r_od_m) * 1000.0
        invalid = ~np.isfinite(t_cem_mm) | (L <= 0)
        df[out_col] = t_cem_mm.where(~invalid, np.nan)
    return df


def add_location_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = ("Bottom_Hole_UTM_Easting_m", "Bottom_Hole_UTM_Northing_m",
                "Surface_Hole_UTM_Easting_m", "Surface_Hole_UTM_Northing_m")
    if all(c in df.columns for c in required):
        dx = df["Bottom_Hole_UTM_Easting_m"] - df["Surface_Hole_UTM_Easting_m"]
        dy = df["Bottom_Hole_UTM_Northing_m"] - df["Surface_Hole_UTM_Northing_m"]
        df["horizontal_displacement_m"] = np.sqrt(dx**2 + dy**2)
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """`spud_decade` = floor(spud year / 10) * 10, e.g. 1987 -> 1980. Kept as
    a plain ordinal integer (not one-hot) since decades are naturally ordered
    and the leak-rate relationship found in EDA is monotonic-ish drift, not
    a nominal category effect."""
    df = df.copy()
    if "spud_date" not in df.columns:
        return df
    spud = pd.to_datetime(df["spud_date"], errors="coerce")
    df["spud_decade"] = (spud.dt.year // 10 * 10).astype(float)
    return df


_EMPTY_STATUS_FEATURES = {
    "op_hist_n_unique_statuses": 0.0,
    "op_hist_n_status_changes": 0.0,
    # NaN, not 0: status id 0 is a real status ("drilling"), so a well with no
    # recorded operation history must not be encoded as if it ended in it.
    "op_hist_last_status_id": np.nan,
}


def _status_trajectory_features(statuses) -> dict:
    """Volatility/endpoint of the well-status sequence carried alongside the
    operation tokens. Non-numeric or missing entries are skipped rather than
    imputed -- a gap in the status log is not a status change."""
    clean = []
    for v in statuses:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            clean.append(f)

    if not clean:
        return dict(_EMPTY_STATUS_FEATURES)

    n_changes = sum(1 for a, b in zip(clean, clean[1:]) if a != b)
    return {
        "op_hist_n_unique_statuses": float(len(set(clean))),
        "op_hist_n_status_changes": float(n_changes),
        "op_hist_last_status_id": float(clean[-1]),
    }


def _op_hist_row_features(tokens, ages, upper_depths, lower_depths, shots_per_m, statuses):
    status_feats = _status_trajectory_features(statuses)
    n = len(tokens)
    if n == 0:
        empty = {name: 0 if name not in ("op_timespan_days", "last_op_age_days", "op_depth_range_m") else 0.0
                 for name in OP_HIST_FEATURE_NAMES if name not in _EMPTY_STATUS_FEATURES}
        empty.update(status_feats)
        return empty

    counts = Counter(tokens)
    n_perf = n_acid = n_squeeze = n_frac = n_plug = n_other = 0
    total_shots = 0.0

    for i, tok in enumerate(tokens):
        is_perf = _token_matches(tok, PERF_SUBSTRINGS)
        is_acid = _token_matches(tok, ACID_SUBSTRINGS)
        is_squeeze = _token_matches(tok, CEMENT_SQUEEZE_SUBSTRINGS)
        is_frac = _token_matches(tok, FRAC_SUBSTRINGS)
        is_plug = _token_matches(tok, PLUG_PACKER_SUBSTRINGS)

        if is_perf:
            n_perf += 1
            if i < len(shots_per_m) and i < len(upper_depths) and i < len(lower_depths):
                interval = max(lower_depths[i] - upper_depths[i], 0.0)
                total_shots += (shots_per_m[i] or 0.0) * interval
        if is_acid:
            n_acid += 1
        if is_squeeze:
            n_squeeze += 1
        if is_frac:
            n_frac += 1
        if is_plug:
            n_plug += 1
        if not (is_perf or is_acid or is_squeeze or is_frac or is_plug):
            n_other += 1

    ages_arr = np.asarray(ages, dtype=float)
    ages_arr = ages_arr[np.isfinite(ages_arr)]
    op_timespan = float(ages_arr.max() - ages_arr.min()) if ages_arr.size else 0.0
    last_op_age = float(ages_arr.max()) if ages_arr.size else 0.0

    upper_arr = np.asarray(upper_depths, dtype=float)
    lower_arr = np.asarray(lower_depths, dtype=float)
    valid = np.isfinite(upper_arr) & np.isfinite(lower_arr) & ((upper_arr > 0) | (lower_arr > 0))
    depth_range = float(lower_arr[valid].max() - upper_arr[valid].min()) if valid.any() else 0.0

    max_repeat = max(counts.values())

    return {
        "n_operations": n, "n_op_acid": n_acid, "n_op_perf": n_perf,
        "n_op_squeeze": n_squeeze, "n_op_frac": n_frac, "n_op_plug_packer": n_plug,
        "n_op_other": n_other, "n_unique_op_types": len(counts), "max_repeat_count": max_repeat,
        "has_repeated_ops": int(max_repeat >= 2), "total_perf_shots": total_shots,
        "op_timespan_days": op_timespan, "last_op_age_days": last_op_age,
        "op_depth_range_m": depth_range,
        **status_feats,
    }


def add_operation_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assumes lifecycle tokens (META_SPUD / META_RIG_RELEASE) already stripped."""
    df = df.copy()
    records = []
    # `op_hist_well_status_id` is parallel to the token list and was trimmed
    # alongside it during lifecycle-token stripping; absent in trimmed-down
    # test frames, so fall back to empty sequences.
    if "op_hist_well_status_id" in df.columns:
        status_lists = df["op_hist_well_status_id"]
    else:
        status_lists = pd.Series([[]] * len(df), index=df.index)
    for tokens, ages, upper_d, lower_d, shots, statuses in zip(
        df["op_hist_tokens"], df["op_hist_ages_days"], df["op_hist_upper_depth_m"],
        df["op_hist_lower_depth_m"], df["op_hist_shots_per_m"], status_lists,
    ):
        records.append(_op_hist_row_features(tokens, ages, upper_d, lower_d, shots, statuses))
    feat_df = pd.DataFrame.from_records(records, index=df.index)
    return pd.concat([df, feat_df], axis=1)


def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_cement_thickness_features(df)
    df = add_location_features(df)
    df = add_temporal_features(df)
    df = add_operation_history_features(df)
    return df