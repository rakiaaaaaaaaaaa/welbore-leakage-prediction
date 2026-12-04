"""Step 2 -- Data Engineering and Preprocessing: orchestrator / CLI entry point.

Usage:
    python run_preprocessing.py                  # full 510k-row dataset
    python run_preprocessing.py --nrows 6000      # smoke test

Pipeline (each stage in its own module, in this order):
    1. cleaning.py            duplicate removal, fix EDA-flagged inconsistencies,
                               lifecycle-token stripping, Q2 target derivation
    2. missingness.py         structural-missingness indicator flags
    3. feature_engineering.py cement thickness, location, operation-history features
    4. encoding.py            one-hot cement type, drop leakage-risk columns
    5. feature_selection.py   explicit redundancy removal, near-dup pruning, VIF
    6. skew_transforms.py     compare/apply log, sqrt, Box-Cox, Yeo-Johnson, quantile
    7. scaling.py             demo train-fit scaling (not baked into saved dataset)
    8. imbalance.py           demo SMOTE/ADASYN/over/under-sampling + class weights

Writes:
    outputs/tables/*.csv + preprocessing_summary.json
    outputs/model_ready_full.csv        (all rows, cleaned + engineered + selected)
    outputs/preprocessing_report.md

No grouped subsample is produced -- step 3 (classical ML) trains on the full
dataset by explicit choice (see 03_classical_ml's docstring), so a
120,001-row cap would go unused.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

from common import config, data_loading  # noqa: E402
import cleaning  # noqa: E402
import missingness  # noqa: E402
import feature_engineering as fe  # noqa: E402
import encoding  # noqa: E402
import feature_selection as fs  # noqa: E402
import skew_transforms as st  # noqa: E402
import scaling  # noqa: E402
import imbalance  # noqa: E402

from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

OUTPUTS_DIR = THIS_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORT_PATH = OUTPUTS_DIR / "preprocessing_report.md"


def parse_args():
    p = argparse.ArgumentParser(description="Step 2: Data Engineering and Preprocessing")
    p.add_argument("--nrows", type=int, default=None, help="Load only the first N rows (smoke test).")
    return p.parse_args()


def grouped_train_test_split(df, group_col=config.GROUP_COL, test_size=0.2, random_state=config.RANDOM_STATE):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df[group_col]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def main():
    args = parse_args()
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    report_data = {}

    print(f"[1/8] Loading data (nrows={args.nrows or 'all'}) ...")
    df = data_loading.load_raw_data(nrows=args.nrows, parse_lists=True)
    print(f"      -> {len(df):,} rows x {df.shape[1]} columns")

    print("[2/8] Cleaning ...")
    df, clean_report = cleaning.run_cleaning(df)
    report_data["cleaning"] = clean_report
    print(f"      -> {len(df):,} rows remain; {clean_report}")

    print("[3/8] Missingness flags ...")
    df = missingness.add_missingness_flags(df)

    print("[4/8] Feature engineering ...")
    df = fe.engineer_all_features(df)
    print(f"      -> {df.shape[1]} columns after engineering")

    print("[5/8] Encoding categorical variables ...")
    df, encoding_report = encoding.run_encoding(df)
    report_data["encoding"] = encoding_report

    print("[6/8] Feature selection ...")
    fs_result = fs.run_feature_selection(df)
    df_selected = fs_result["df_clean"]
    final_features = fs_result["final_features"]
    report_data["feature_selection"] = {
        "n_candidate_features": len(fs_result["candidate_features"]),
        "n_dropped_near_dup": len(fs_result["dropped_near_dup"]),
        "n_final_features": len(final_features),
        "dropped_near_dup": fs_result["dropped_near_dup"],
    }
    fs_result["near_dup_pairs"].to_csv(TABLES_DIR / "near_duplicate_pairs.csv", index=False)
    fs_result["vif_history"].to_csv(TABLES_DIR / "vif_prune_history.csv", index=False)
    fs_result["final_vif"].to_csv(TABLES_DIR / "final_vif.csv", header=["vif"])
    pd.Series(final_features, name="feature").to_csv(TABLES_DIR / "final_features.csv", index=False)

    keep_cols = list(dict.fromkeys(
        final_features + [config.GROUP_COL, "UWI", config.TARGET_Q1, config.TARGET_Q2, config.TARGET_Q3]
    ))
    keep_cols = [c for c in keep_cols if c in df_selected.columns]
    model_ready = df_selected[keep_cols].copy()

    # Operation-history token/age sequences aren't a candidate tabular feature
    # (list-valued, excluded from feature selection) and can't round-trip
    # through CSV, but step 4 (deep learning: LSTM/Transformer sequence
    # encoder) needs them. Persisted separately, same row order/index as
    # model_ready_full.csv, so the two can be aligned positionally.
    seq_cols = [c for c in ("op_hist_tokens", "op_hist_ages_days") if c in df_selected.columns]
    if seq_cols:
        df_selected[seq_cols].to_pickle(OUTPUTS_DIR / "op_hist_sequences.pkl")

    print("[7/8] Skew handling, scaling, and imbalance demos (grouped 80/20 split) ...")
    train_df, test_df = grouped_train_test_split(model_ready)

    # Binary flags/one-hot dummies are trivially "skewed" whenever a category
    # is rare -- transforming a 0/1 indicator isn't meaningful, so skew
    # handling is scoped to genuinely continuous features (>2 distinct values).
    skew_candidates = [c for c in final_features
                        if c in model_ready.columns and model_ready[c].dropna().nunique() > 2]
    skew_candidates = list(dict.fromkeys(skew_candidates + [config.TARGET_Q3]))
    skew_comparison = st.compare_transforms(model_ready, skew_candidates)
    skew_comparison.to_csv(TABLES_DIR / "skew_transform_comparison.csv", index=False)

    scale_cols = [c for c in final_features if c in model_ready.columns][:15]
    scaling_report = scaling.demo_scaling(train_df, test_df, scale_cols, kind="standard")
    scaling_report.to_csv(TABLES_DIR / "scaling_demo.csv", index=False)

    imb_cols = [c for c in final_features if c in model_ready.columns]
    imb_report = imbalance.demo_resampling(train_df[imb_cols], train_df[config.TARGET_Q1])
    imb_report.to_csv(TABLES_DIR / "imbalance_demo.csv", index=False)

    print("[8/8] Saving model-ready dataset ...")
    model_ready.to_csv(OUTPUTS_DIR / "model_ready_full.csv", index=False)

    report_data["dataset_sizes"] = {
        "n_rows_full": len(model_ready),
        "n_final_features": len(final_features),
    }
    with open(TABLES_DIR / "preprocessing_summary.json", "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    elapsed = time.time() - t0
    report = render_report(report_data, fs_result, skew_comparison, scaling_report, imb_report, elapsed)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"\nDone in {elapsed:.1f}s. Report: {REPORT_PATH}")
    print(f"Model-ready dataset: {OUTPUTS_DIR / 'model_ready_full.csv'} "
          f"({len(model_ready):,} rows x {len(keep_cols)} cols)")


def render_report(report_data, fs_result, skew_comparison, scaling_report, imb_report, elapsed_s) -> str:
    clean = report_data["cleaning"]
    enc = report_data["encoding"]
    sizes = report_data["dataset_sizes"]
    fsel = report_data["feature_selection"]

    lines = []
    lines.append("# Step 2 -- Data Engineering and Preprocessing Report\n")
    lines.append(f"Generated in {elapsed_s:.1f}s.\n")

    lines.append("## 1. Data cleaning\n")
    lines.append(f"- Full-row duplicates dropped: **{clean['duplicates'].get('full_row_duplicates_dropped', 0):,}**")
    lines.append(f"- Duplicate (UWI, event_date) pairs dropped: "
                  f"**{clean['duplicates'].get('uwi_event_date_duplicates_dropped', 0):,}**")
    inc = clean["inconsistencies"]
    lines.append(f"- Rows with negative `age_days` dropped: **{inc.get('negative_age_days_dropped', 0):,}** "
                  f"(physically impossible, too few to be systematic)")
    lines.append(f"- Rows with `conductor_shoe_depth_m` > `surface_shoe_depth_m` nulled (both columns): "
                  f"**{inc.get('conductor_deeper_than_surface_nulled', 0):,}**")
    lines.append(f"- Rows before -> after cleaning: {inc.get('rows_before', 0):,} -> {inc.get('rows_after', 0):,}\n")

    tc = clean.get("target_consistency", {})
    if tc:
        lines.append("**Target consistency audit** (read-only, no rows dropped -- see step 1 EDA section 3):\n")
        if "no_leak_flag_but_positive_flow_pct" in tc:
            lines.append(f"- `leakage_exists=0` but `inferred_flow_m3d>0`: "
                          f"**{tc['no_leak_flag_but_positive_flow_pct']:.2f}%** of rows.")
        if "leak_flag_but_zero_flow_pct" in tc:
            lines.append(f"- `leakage_exists=1` but `inferred_flow_m3d=0`: "
                          f"**{tc['leak_flag_but_zero_flow_pct']:.2f}%** of rows (expected for wells "
                          f"detected as leaking before flow was first measured).")
        if "wells_with_conflicting_leak_label_pct" in tc:
            lines.append(f"- Wells with conflicting `leakage_exists` across their event rows: "
                          f"**{tc['wells_with_conflicting_leak_label_pct']:.2f}%** -- expected for a well "
                          f"transitioning to leaking over time, but it is why **grouped CV in step 3 must "
                          f"split by well/License, never by row**: a row-level split could put a well's "
                          f"pre-leak and post-leak rows in different folds and leak label information "
                          f"across the split.")
        lines.append("")

    lines.append("## 2. Missing value strategy\n")
    lines.append("Casing/cement fields missing because a well never had that string (structural, not "
                  "random) get an explicit `*__missing` indicator flag rather than imputed values. "
                  "`shut_in_pressure_kpa` (~30% missing) gets the same treatment -- not every well has a "
                  "recorded shut-in pressure test. Gradient-boosting models train on the numeric column "
                  "with NaN intact (native missingness splits); linear/RF baselines impute **inside** "
                  "their CV pipeline at modeling time (step 3), never globally here, to avoid leaking "
                  "test-fold statistics.\n")

    lines.append("## 3. Feature engineering\n")
    lines.append("- Annular cement thickness per casing string (physics formula, cemented length "
                  "falls back to shoe depth).")
    lines.append("- `horizontal_displacement_m` (surface -> bottom hole).")
    lines.append("- `spud_decade` (new) -- step 1 EDA found leak rate swings from 3.3% to 41.7% across "
                  "spud decades; encoded as an ordinal feature since construction-era effects aren't the "
                  "same signal as raw well age.")
    lines.append("- 14 operation-history counts/timings derived from `op_hist_tokens` after lifecycle-token "
                  "stripping (acid/perf/squeeze/frac/plug-packer counts, timespan, repeat operations, etc.).")
    lines.append("- 3 well-status-trajectory features (new) from the parallel `op_hist_well_status_id` list: "
                  "`op_hist_n_unique_statuses`, `op_hist_n_status_changes`, `op_hist_last_status_id`. "
                  "`well_status_id` is only the status at the reporting event; these say how volatile that "
                  "status has been over the well's operational history and which status it was last worked "
                  "in. `op_hist_last_status_id` is NaN (not 0) for wells with no recorded operations, since "
                  "status id 0 is itself a real status.\n")

    lines.append("## 4. Encoding categorical variables\n")
    lines.append(f"- Dropped as raw text (154 free-text categories, redundant with the numeric "
                  f"`well_status_id`): `{enc['dropped_leakage_risk_columns']}`")
    for col, info in enc.get("frequency_encoding", {}).items():
        lines.append(f"- Frequency-encoded `{col}` -> `{info['encoded_column']}`: "
                      f"{info['n_categories']} categories collapsed to one column holding each row's "
                      f"status prevalence ({info['n_missing']:,} missing left as NaN). Target-independent, "
                      f"so it carries category prevalence across a split, not held-out label information.")
    lines.append("- One-hot encoded `*_dominant_cement_type` (5 casing strings), missing values filled "
                  "with an explicit `no_cement_record` category:\n")
    for col, info in enc["cement_type_encoding"].items():
        lines.append(f"  - `{col}`: {info['n_categories']} categories, "
                      f"{info['n_filled_missing']:,} missing filled")
    lines.append("")

    lines.append("## 5. Feature selection\n")
    lines.append(f"- Candidate numeric features after explicit redundancy removal: "
                  f"**{fsel['n_candidate_features']}**")
    lines.append(f"- Dropped as near-duplicates (|Spearman r| >= {config.NEAR_DUP_SPEARMAN_THRESHOLD}): "
                  f"**{fsel['n_dropped_near_dup']}** -> `{fsel['dropped_near_dup']}`")
    lines.append(f"- Final feature count after VIF pruning (threshold {config.VIF_THRESHOLD}): "
                  f"**{fsel['n_final_features']}**")
    lines.append("- Full lists: `tables/near_duplicate_pairs.csv`, `tables/vif_prune_history.csv`, "
                  "`tables/final_vif.csv`, `tables/final_features.csv`\n")

    lines.append("## 6. Handling skewed data\n")
    lines.append(
        "Compared log1p / sqrt / Box-Cox / Yeo-Johnson / quantile transforms per feature "
        "(`tables/skew_transform_comparison.csv`), picking whichever minimises |skewness|. "
        "Box-Cox requires strictly positive input so is skipped for zero-inflated columns "
        "(most cement/casing fields); Yeo-Johnson handles zero and negative values and wins "
        "for those. Top results:\n"
    )
    lines.append("| feature | original skew | best method | best |skew| |")
    lines.append("|---|---|---|---|")
    for _, r in skew_comparison.head(10).iterrows():
        lines.append(f"| {r['feature']} | {r['original_skew']:.2f} | {r['best_method']} | {r['best_abs_skew']:.2f} |")
    lines.append("\nTransforms are refit per-fold at modeling time, not baked into the saved dataset "
                  "(same leakage argument as scaling below); this stage only identifies which method "
                  "to use for each feature.\n")

    lines.append("## 7. Scaling and normalization\n")
    lines.append("StandardScaler fit on an 80% grouped-by-License train split, applied to the held-out "
                  "20% -- demonstrates the transform without leaking test statistics into the fit. "
                  "Full table: `tables/scaling_demo.csv`. Only linear/distance-based models need this; "
                  "tree ensembles (RF/XGBoost/LightGBM) are scale-invariant and skip it.\n")
    if len(scaling_report):
        r = scaling_report.iloc[0]
        lines.append(f"Example (`{r['feature']}`): train mean {r['train_mean_before']:.2f} -> "
                      f"{r['train_mean_after']:.2f}, train std {r['train_std_before']:.2f} -> "
                      f"{r['train_std_after']:.2f} after scaling.\n")

    lines.append("## 8. Class imbalance handling (Q1)\n")
    lines.append("Compared on the training split only: SMOTE, ADASYN, random over/undersampling, and "
                  "class weights. Full table: `tables/imbalance_demo.csv`.\n")
    lines.append("| method | n_rows | n_positive | n_negative | positive % |")
    lines.append("|---|---|---|---|---|")
    for _, r in imb_report.iterrows():
        if r.get("n_rows") is None:
            continue
        lines.append(f"| {r['method']} | {r['n_rows']:,} | {r['n_positive']:,} | "
                      f"{r['n_negative']:,} | {r['positive_pct']:.1f}% |")
    lines.append("\nResampling must be refit inside each CV training fold (never before splitting), same "
                  "as scaling. `class_weight=\"balanced\"` is what the original classical models actually "
                  "use in step 3, since it needs no resampling and so carries zero leakage risk; "
                  "SMOTE/ADASYN/over/under-sampling are provided here as the alternatives requested.\n")

    lines.append("## 9. Output\n")
    lines.append(f"- `model_ready_full.csv`: **{sizes['n_rows_full']:,} rows x "
                  f"{sizes['n_final_features']} features** (+ ID/group/target columns)")
    lines.append("- No grouped subsample is produced -- step 3 trains on the full dataset by explicit "
                  "choice, so a capped subsample would go unused.")

    return "\n".join(lines)


if __name__ == "__main__":
    main()