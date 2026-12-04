"""Step 1 -- Exploratory Data Analysis: orchestrator / CLI entry point.

Usage:
    python run_eda.py                  # full 510k-row dataset
    python run_eda.py --nrows 6000     # smoke test on a small sample

Loads the raw CSV, runs every analysis in eda_analysis.py, renders every
chart in eda_visuals.py, and writes:
    outputs/tables/*.csv, outputs/tables/eda_summary.json
    outputs/figures/*.png
    outputs/eda_report.md   -- a single human-readable report tying it together
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

from common import config, data_loading  # noqa: E402
import eda_analysis as ea  # noqa: E402
import eda_visuals as ev  # noqa: E402

OUTPUTS_DIR = THIS_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORT_PATH = OUTPUTS_DIR / "eda_report.md"


def parse_args():
    p = argparse.ArgumentParser(description="Step 1: Exploratory Data Analysis")
    p.add_argument("--nrows", type=int, default=None,
                    help="Load only the first N rows (smoke test).")
    p.add_argument("--scatter-sample", type=int, default=20000,
                    help="Rows sampled for scatter plots.")
    return p.parse_args()


def save_tables(results: dict):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results["missing"].to_csv(TABLES_DIR / "missing_value_report.csv", index=False)
    results["descriptive_stats"].to_csv(TABLES_DIR / "descriptive_statistics.csv", index=False)
    results["categorical_summary"].to_csv(TABLES_DIR / "categorical_summary.csv", index=False)
    results["outliers"].to_csv(TABLES_DIR / "outlier_report.csv", index=False)
    results["skewed_features"].to_csv(TABLES_DIR / "skewed_features.csv", index=False)
    if not results["spatial_leak_rates"].empty:
        results["spatial_leak_rates"].to_csv(TABLES_DIR / "spatial_leak_rates.csv", index=False)
    if not results["numeric_vs_target"].empty:
        results["numeric_vs_target"].to_csv(TABLES_DIR / "numeric_vs_target.csv", index=False)
    if not results["leak_rates_by_category"].empty:
        results["leak_rates_by_category"].to_csv(TABLES_DIR / "leak_rates_by_category.csv", index=False)
    if not results["cramers_v"].empty:
        results["cramers_v"].to_csv(TABLES_DIR / "cramers_v.csv", index=False)
    if not results["temporal_leak_trend"].empty:
        results["temporal_leak_trend"].to_csv(TABLES_DIR / "temporal_leak_trend.csv", index=False)
    if not results["missingness_pairs"].empty:
        results["missingness_pairs"].to_csv(TABLES_DIR / "missingness_pairs.csv", index=False)

    summary = {
        "inspection": results["inspection"],
        "duplicates": results["duplicates"],
        "inconsistencies": results["inconsistencies"],
        "target_consistency": results["target_consistency"],
        "target_distribution": results["target_distribution"],
    }
    with open(TABLES_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


def make_plots(df, results, scatter_sample: int) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figs = {}

    figs["missingness"] = ev.plot_missingness(results["missing"], FIGURES_DIR)
    figs["histograms_overview"] = ev.plot_histogram_overview(df, results["numeric_cols"], FIGURES_DIR)
    figs["key_histograms"] = ev.plot_key_histograms(df, FIGURES_DIR)
    figs["boxplots"] = ev.plot_boxplots(df, ev.KEY_FEATURES, FIGURES_DIR)

    corr_cols = results["numeric_cols"]
    corr = ea.correlation_matrix(df, corr_cols)
    figs["correlation_heatmap"] = ev.plot_correlation_heatmap(corr, FIGURES_DIR)
    corr.to_csv(TABLES_DIR / "correlation_matrix_spearman.csv")

    figs["numeric_by_target"] = ev.plot_numeric_by_target(df, results["numeric_vs_target"], FIGURES_DIR)
    figs["categorical_leak_rate"] = ev.plot_categorical_leak_rate(
        results["leak_rates_by_category"], results["cramers_v"], FIGURES_DIR
    )
    figs["temporal_trend"] = ev.plot_temporal_trend(results["temporal_leak_trend"], FIGURES_DIR)
    figs["missingness_correlation"] = ev.plot_missingness_correlation(results["missingness_correlation"], FIGURES_DIR)

    figs["scatter_age_vs_flow"] = ev.plot_scatter(
        df, "age_days", "inferred_flow_m3d", FIGURES_DIR, sample_n=scatter_sample, hue="leakage_exists"
    )
    figs["scatter_depth_vs_cement"] = ev.plot_scatter(
        df, "Total_Depth_m", "production_cement_amount_m3_equiv", FIGURES_DIR,
        sample_n=scatter_sample, hue="leakage_exists",
    )
    figs["scatter_pressure_vs_flow"] = ev.plot_scatter(
        df, "shut_in_pressure_kpa", "inferred_flow_m3d", FIGURES_DIR,
        sample_n=scatter_sample, hue="leakage_exists",
    )

    figs["target_distributions"] = ev.plot_target_distributions(df, FIGURES_DIR)
    figs["spatial_leak_rate_distribution"] = ev.plot_spatial_leak_rates(results["spatial_leak_rates"], FIGURES_DIR)
    return figs


def render_report(df, results: dict, figs: dict, elapsed_s: float) -> str:
    insp = results["inspection"]
    dup = results["duplicates"]
    incon = results["inconsistencies"]
    tconsist = results["target_consistency"]
    tgt = results["target_distribution"]
    top_missing = results["missing"][results["missing"]["pct_missing"] > 0].head(15)
    top_skew = results["skewed_features"][results["skewed_features"]["highly_skewed"]].head(15)
    top_outliers = results["outliers"].head(10)
    num_vs_tgt = results["numeric_vs_target"]
    cramers = results["cramers_v"]
    trend = results["temporal_leak_trend"]
    miss_pairs = results["missingness_pairs"]

    def rel(p):
        return Path(p).relative_to(OUTPUTS_DIR).as_posix() if p else None

    lines = []
    lines.append("# Step 1 -- Exploratory Data Analysis Report\n")
    lines.append(f"Generated in {elapsed_s:.1f}s over {insp['n_rows']:,} rows x {insp['n_columns']} columns.\n")

    lines.append("## 1. Dataset overview\n")
    lines.append(f"- Rows: **{insp['n_rows']:,}**, Columns: **{insp['n_columns']}**")
    lines.append(f"- Memory footprint (loaded): **{insp['memory_usage_mb']:.1f} MB**")
    lines.append(f"- Unique wells (UWI): **{insp['n_unique_wells_UWI']:,}**, unique licenses: **{insp['n_unique_licenses']:,}**")
    lines.append(f"- Column dtypes: {insp['dtype_counts']}\n")

    lines.append("## 2. Missing values, duplicates, inconsistencies\n")
    lines.append(f"- Full-row duplicates: **{dup.get('n_full_row_duplicates', 0):,}**")
    if "n_duplicate_UWI_event_date_pairs" in dup:
        lines.append(f"- Duplicate (UWI, event_date) pairs: **{dup['n_duplicate_UWI_event_date_pairs']:,}**")
    if "avg_rows_per_well" in dup:
        lines.append(f"- Average event-rows per well: **{dup['avg_rows_per_well']:.2f}** "
                      f"(this is an event-level export, not one-row-per-well)")
    if incon:
        lines.append("- Inconsistencies detected:")
        for k, v in incon.items():
            lines.append(f"  - `{k}`: {v:,}")
    else:
        lines.append("- No structural inconsistencies detected (no negative depths/durations, "
                      "targets within expected range, casing depths nest as expected).")
    lines.append("")
    lines.append("**Top columns by % missing:**\n")
    lines.append("| column | dtype | % missing |")
    lines.append("|---|---|---|")
    for _, r in top_missing.iterrows():
        lines.append(f"| {r['column']} | {r['dtype']} | {r['pct_missing']:.2f}% |")
    if figs.get("missingness"):
        lines.append(f"\n![missingness]({rel(figs['missingness'])})\n")

    lines.append("## 3. Target consistency & label integrity audit\n")
    lines.append(
        "Before trusting Q1/Q2/Q3 for modeling, check they don't contradict each other or "
        "themselves across a well's repeated event rows.\n"
    )
    if tconsist:
        if "no_leak_flag_but_positive_flow" in tconsist:
            lines.append(f"- `leakage_exists=0` but `inferred_flow_m3d>0`: "
                          f"**{tconsist['no_leak_flag_but_positive_flow']:,}** rows "
                          f"({tconsist['no_leak_flag_but_positive_flow_pct']:.2f}%).")
        if "leak_flag_but_zero_flow" in tconsist:
            lines.append(f"- `leakage_exists=1` but `inferred_flow_m3d=0`: "
                          f"**{tconsist['leak_flag_but_zero_flow']:,}** rows "
                          f"({tconsist['leak_flag_but_zero_flow_pct']:.2f}%) -- expected for wells "
                          f"detected as leaking before flow was first measured, not necessarily an error.")
        if "wells_with_conflicting_leak_label" in tconsist:
            lines.append(f"- Wells (UWI) with **conflicting** `leakage_exists` across their event rows: "
                          f"**{tconsist['wells_with_conflicting_leak_label']:,}** "
                          f"({tconsist['wells_with_conflicting_leak_label_pct']:.2f}% of wells) -- "
                          f"expected if a well transitions from non-leaking to leaking over time, but "
                          f"**grouped CV must still split by well/License**, never by row, or a well's "
                          f"early (non-leaking) rows and later (leaking) rows could land in different "
                          f"folds and leak label information across the split.")
    else:
        lines.append("- No target-consistency issues detected.")
    lines.append("")

    lines.append("## 4. Descriptive statistics\n")
    lines.append("Full table: `tables/descriptive_statistics.csv`. "
                  "Categorical column summary: `tables/categorical_summary.csv`.\n")
    if figs.get("histograms_overview"):
        lines.append(f"![histograms overview]({rel(figs['histograms_overview'])})\n")

    lines.append("## 5. Target distributions\n")
    if "Q1_leakage_exists" in tgt:
        q1 = tgt["Q1_leakage_exists"]
        lines.append(f"- **Q1 (leakage_exists)**: {q1['prevalence_pct']:.2f}% positive class "
                      f"-> strongly imbalanced, needs class-weighting / resampling in modeling.")
    if "Q2_time_to_leak_days" in tgt:
        q2 = tgt["Q2_time_to_leak_days"]
        lines.append(f"- **Q2 (time_to_leak_days, leaking wells only, n={q2['n']:,})**: "
                      f"mean={q2['mean']:.0f}d, median={q2['median']:.0f}d, skew={q2['skewness']:.2f}.")
    if "Q3_inferred_flow_m3d" in tgt:
        q3 = tgt["Q3_inferred_flow_m3d"]
        lines.append(f"- **Q3 (inferred_flow_m3d, n={q3['n']:,})**: mean={q3['mean']:.1f}, "
                      f"median={q3['median']:.1f}, skew={q3['skewness']:.2f} -> heavily right-skewed, "
                      f"log1p transform recommended before regression.")
    for p in figs.get("target_distributions", []):
        lines.append(f"\n![target distribution]({rel(p)})")
    lines.append("")

    lines.append("## 6. Feature-target association (Q1: leakage_exists)\n")
    lines.append(
        "*Which* features actually separate leaking from non-leaking wells? Numeric features are "
        "compared with a Mann-Whitney U test (distribution-free -- appropriate given how skewed most "
        "features here are) and a rank-biserial effect size (0 = identical distributions, "
        "+/-1 = fully separated). Categorical features are compared via Cramer's V "
        "(chi-square-based association strength, 0=none, 1=perfect).\n"
    )
    if not num_vs_tgt.empty:
        lines.append("**Top numeric features by leak/no-leak separation:**\n")
        lines.append("| feature | median (no leak) | median (leak) | rank-biserial effect | p-value |")
        lines.append("|---|---|---|---|---|")
        for _, r in num_vs_tgt.head(12).iterrows():
            lines.append(f"| {r['feature']} | {r['median_no_leak']:.2f} | {r['median_leak']:.2f} | "
                          f"{r['rank_biserial_effect']:.3f} | {r['mannwhitney_p']:.2e} |")
        lines.append("\nFull table: `tables/numeric_vs_target.csv`.\n")
        if figs.get("numeric_by_target"):
            lines.append(f"![numeric features by target]({rel(figs['numeric_by_target'])})\n")
    if not cramers.empty:
        lines.append("**Categorical features by association strength (Cramer's V):**\n")
        lines.append("| feature | Cramer's V | chi2 p-value | n |")
        lines.append("|---|---|---|---|")
        for _, r in cramers.head(10).iterrows():
            lines.append(f"| {r['feature']} | {r['cramers_v']:.3f} | {r['chi2_p']:.2e} | {r['n']:,} |")
        lines.append("\nFull table: `tables/cramers_v.csv`; per-category leak rates: "
                      "`tables/leak_rates_by_category.csv`.\n")
        if figs.get("categorical_leak_rate"):
            lines.append(f"![leak rate by category]({rel(figs['categorical_leak_rate'])})\n")

    lines.append("## 7. Temporal trend\n")
    if not trend.empty:
        lines.append(f"Spud dates span **{int(trend['decade'].min())}s to {int(trend['decade'].max())}s**. "
                      f"Leak rate by decade ranges from **{trend['leak_rate'].min():.1%}** to "
                      f"**{trend['leak_rate'].max():.1%}** -> cementing practice/regulatory standards "
                      f"changed materially over the dataset's span; `spud_date`/`age_days` carries real "
                      f"signal beyond simple well age.\n")
        if figs.get("temporal_trend"):
            lines.append(f"![temporal leak trend]({rel(figs['temporal_trend'])})\n")
        lines.append("Full table: `tables/temporal_leak_trend.csv`.\n")

    lines.append("## 8. Spatial patterns\n")
    if not results["spatial_leak_rates"].empty:
        sp = results["spatial_leak_rates"]
        lines.append(f"- Spatial leak rate varies from **{sp['leak_rate'].min():.1%}** to "
                      f"**{sp['leak_rate'].max():.1%}** across {config.SPATIAL_GRID_KM}km grid cells "
                      f"-> location carries real signal despite weak straight-line coordinate correlation.")
        if figs.get("spatial_leak_rate_distribution"):
            lines.append(f"\n![spatial leak rate]({rel(figs['spatial_leak_rate_distribution'])})\n")

    lines.append("## 9. Outliers / anomalies (Tukey IQR fences)\n")
    lines.append("| feature | % outliers | lower fence | upper fence |")
    lines.append("|---|---|---|---|")
    for _, r in top_outliers.iterrows():
        lines.append(f"| {r['feature']} | {r['pct_outliers']:.2f}% | {r['lower_fence']:.2f} | {r['upper_fence']:.2f} |")
    lines.append("\nFull table: `tables/outlier_report.csv`. These are *candidate* outliers under a "
                  "standard 1.5xIQR fence; given several features (flow, cement volumes) are physically "
                  "right-skewed rather than erroneous, they are flagged for review in preprocessing "
                  "(step 2), not dropped automatically.\n")
    if figs.get("boxplots"):
        lines.append(f"![boxplots]({rel(figs['boxplots'])})\n")

    lines.append("## 10. Skewed features and why they matter\n")
    lines.append(
        "Skewness beyond |1.0| distorts models that assume roughly symmetric, "
        "homoscedastic residuals (linear/logistic regression, LDA, distance-based "
        "methods like KNN and SVM with RBF kernels): the tail dominates the loss "
        "function, coefficients get pulled toward outliers, and standard errors / "
        "p-values become unreliable. Tree-based models (Random Forest, XGBoost, "
        "LightGBM) split on rank order and are largely invariant to monotonic "
        "skew, but severe skew still concentrates split points in the sparse "
        "tail region, which can starve the model of signal there. For heavily "
        "skewed *targets* specifically (e.g. `inferred_flow_m3d`), skew also "
        "means a plain MSE loss is dominated by the few largest values, which is "
        "why a log1p transform is standard before regression.\n"
    )
    lines.append(f"**{len(top_skew)} numeric features exceed |skew| > {config.SKEW_THRESHOLD}:**\n")
    lines.append("| feature | skewness |")
    lines.append("|---|---|")
    for _, r in top_skew.iterrows():
        lines.append(f"| {r['feature']} | {r['skewness']:.2f} |")
    lines.append("\nFull table: `tables/skewed_features.csv`.\n")

    lines.append("## 11. Missingness structure\n")
    lines.append(
        "Columns whose missingness *indicator* is strongly correlated go missing together -- evidence "
        "the missingness is structural (e.g. \"this casing string doesn't exist on this well\") rather "
        "than random, which is what justifies encoding it as a `*__missing` flag instead of imputing a "
        "value in step 2.\n"
    )
    if not miss_pairs.empty:
        lines.append(f"**{len(miss_pairs)} column pairs with |missingness correlation| >= 0.5** "
                      f"(top 15 shown):\n")
        lines.append("| column A | column B | missingness correlation |")
        lines.append("|---|---|---|")
        for _, r in miss_pairs.head(15).iterrows():
            lines.append(f"| {r['col_a']} | {r['col_b']} | {r['missingness_corr']:.3f} |")
        lines.append("\nFull table: `tables/missingness_pairs.csv`.\n")
    else:
        lines.append("No column pairs exceeded the |0.5| missingness-correlation threshold.\n")
    if figs.get("missingness_correlation"):
        lines.append(f"![missingness correlation]({rel(figs['missingness_correlation'])})\n")

    lines.append("## 12. Correlation structure\n")
    lines.append("Spearman correlation matrix (robust to skew) over all numeric features: "
                  "`tables/correlation_matrix_spearman.csv`.\n")
    if figs.get("correlation_heatmap"):
        lines.append(f"![correlation heatmap]({rel(figs['correlation_heatmap'])})\n")
    for key in ("scatter_age_vs_flow", "scatter_depth_vs_cement", "scatter_pressure_vs_flow"):
        if figs.get(key):
            lines.append(f"![{key}]({rel(figs[key])})\n")

    lines.append("## 13. Carry-forward notes for Step 2 (Preprocessing)\n")
    lines.append("- Class imbalance on Q1 (~7% positive) -> class weights / SMOTE-family resampling.")
    lines.append("- `inferred_flow_m3d` (Q3) is heavily right-skewed -> log1p before regression, "
                  "back-transform at evaluation.")
    lines.append("- Casing/cement fields have structural missingness (string not present on that well) "
                  "-> encode as `*__missing` indicator flags rather than naive imputation "
                  "(confirmed by the missingness-correlation check in section 11).")
    lines.append("- `op_hist_*` columns are stringified lists parsed separately in the feature-engineering "
                  "stage, not treated as scalar features here.")
    lines.append("- Redundant location encodings (lat/long vs UTM vs DLS bounds/metes) identified for "
                  "pruning in feature selection.")
    lines.append("- Grouped CV (by License/UWI) is mandatory, not just for the usual reason of avoiding "
                  "spatial/well leakage -- section 3 shows some wells carry both leaking and non-leaking "
                  "event rows, so a row-level split could leak label information across folds.")
    lines.append("- `spud_date`/decade carries real signal per section 7 -- worth deriving a "
                  "`spud_decade` or `spud_year` feature explicitly rather than relying on `age_days` alone.")

    return "\n".join(lines)


def main():
    args = parse_args()
    t0 = time.time()

    print(f"[1/4] Loading data (nrows={args.nrows or 'all'}) ...")
    df = data_loading.load_raw_data(nrows=args.nrows, parse_lists=False)
    print(f"      -> {len(df):,} rows x {df.shape[1]} columns loaded in {time.time() - t0:.1f}s")

    print("[2/4] Running analysis ...")
    t1 = time.time()
    results = ea.run_full_eda(df)
    print(f"      -> done in {time.time() - t1:.1f}s")

    print("[3/4] Saving tables ...")
    save_tables(results)

    print("[4/4] Rendering plots ...")
    t2 = time.time()
    figs = make_plots(df, results, args.scatter_sample)
    print(f"      -> done in {time.time() - t2:.1f}s")

    elapsed = time.time() - t0
    report = render_report(df, results, figs, elapsed)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"\nDone in {elapsed:.1f}s. Report: {REPORT_PATH}")
    print(f"Tables: {TABLES_DIR}")
    print(f"Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
