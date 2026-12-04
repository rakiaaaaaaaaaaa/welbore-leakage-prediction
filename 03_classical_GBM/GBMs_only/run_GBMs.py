"""Step 3 -- Classical Machine Learning: orchestrator / CLI entry point.

Trains on the FULL preprocessed dataset (510,397 rows) -- step 2 produces no
subsample, full-data training was chosen explicitly, accepting the longer
runtime this implies. See cv.py's docstring for how hyperparameter tuning is
scoped to stay tractable at this row count (tune once, not nested).

Usage:
    python run_classical_ml.py                  # full-data run
    python run_classical_ml.py --nrows 6000      # smoke test (loads a
                                                  # head-slice of the model-
                                                  # ready CSV, not the raw data)
    python run_classical_ml.py --n-iter 3        # fewer tuning iterations
    python run_classical_ml.py --tasks q3        # re-run only Q3 (e.g. after
                                                  # the target changed), reusing
                                                  # Q1/Q2's existing saved outputs

Three tasks:
    Q1  leakage_exists            classification, all rows, all final features
    Q2  time_to_leak_days         regression, leaking wells only, age_days
                                   excluded from features (it IS the target)
    Q3  inferred_flow_m3d         regression, leaking wells with a measured
                                   flow only -- run through TWO candidate
                                   families and reported side by side:
                                     (a) log1p target + squared-error models
                                         (Ridge/Tree/RF/HistGB/XGB/LGBM/CB)
                                     (b) zero-inflated-severity specialists on
                                         the RAW target: Tweedie-loss LightGBM/
                                         XGBoost/CatBoost + a hurdle
                                         (two-part: P(flow>0) x E[flow|>0])
                                         model -- see models.py's docstring
                                         for why (21.9% exact zeros among
                                         leaking wells, skew ~18).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

from common import config  # noqa: E402
import models  # noqa: E402
import cv  # noqa: E402
import evaluation as ev  # noqa: E402

PREPROCESSING_OUTPUTS = THIS_DIR.parent / "02_preprocessing" / "outputs"
OUTPUTS_DIR = THIS_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORT_PATH = OUTPUTS_DIR / "classical_ml_report.md"


def parse_args():
    p = argparse.ArgumentParser(description="Step 3: Classical Machine Learning")
    p.add_argument("--nrows", type=int, default=None, help="Use only the first N rows of the model-ready CSV (smoke test).")
    p.add_argument("--n-iter", type=int, default=config.N_TUNING_ITER, help="RandomizedSearchCV iterations.")
    p.add_argument("--inner-folds", type=int, default=3, help="Inner grouped folds for tuning.")
    p.add_argument("--n-folds", type=int, default=config.N_FOLDS, help="Outer grouped folds for OOF evaluation.")
    p.add_argument("--tasks", nargs="+", default=["q1", "q2", "q3"], choices=["q1", "q2", "q3"],
                    help="Which task(s) to (re)run. Skipped tasks reuse their existing saved outputs "
                         "(tables/models untouched) -- e.g. `--tasks q3` re-runs only Q3 against a "
                         "changed target without redoing Q1/Q2's Optuna sweeps.")
    return p.parse_args()


def save_oof_predictions(path: Path, y_true, results: dict, transform=None):
    """Persist every model's OOF prediction array alongside the ground truth
    -- step 5 (model comparison) needs the raw predictions, not just the
    summary metrics, to draw ROC/PR curves and residual plots."""
    out = pd.DataFrame({"y_true": np.asarray(y_true)})
    for name, res in results.items():
        pred = res["oof_predictions"]
        out[name] = transform(pred) if transform else pred
    out.to_csv(path, index=False)


def usable_features(df: pd.DataFrame, features: list, min_unique: int = 2) -> list:
    """Drop features constant or entirely missing within this particular row
    subset (Q2/Q3 restrict to leaking wells, where a rare casing string can
    end up with <2 distinct values even though it's informative at full
    scale) -- HistGradientBoosting's binning step breaks on such columns."""
    nunique = df[features].nunique(dropna=True)
    return [f for f in features if nunique.get(f, 0) >= min_unique]


def main():
    args = parse_args()
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading model-ready data (full dataset, per user's full-data-training choice) ...")
    df = pd.read_csv(PREPROCESSING_OUTPUTS / "model_ready_full.csv", nrows=args.nrows)
    final_features = pd.read_csv(PREPROCESSING_OUTPUTS / "tables" / "final_features.csv")["feature"].tolist()
    final_features = [f for f in final_features if f in df.columns]
    print(f"      -> {len(df):,} rows, {len(final_features)} candidate features, "
          f"{df[config.GROUP_COL].nunique():,} licenses")

    model_kwargs = dict(n_iter=args.n_iter, inner_folds=args.inner_folds, n_folds=args.n_folds,
                         gpu_model_names=models.GPU_MODEL_NAMES)

    # -----------------------------------------------------------------
    q1_results = None
    if "q1" in args.tasks:
        print("\n[2/4] Q1: leakage classification (all rows) ...")
        t_q1 = time.time()
        q1_features = usable_features(df, final_features)
        X1, y1, groups1 = df[q1_features], df[config.TARGET_Q1], df[config.GROUP_COL]
        q1_results = cv.run_task_models(X1, y1, groups1, "classification", models.get_registry("classification"), **model_kwargs)
        q1_table = ev.build_classification_table(q1_results, y1)
        print(q1_table.to_string(index=False))
        q1_table.to_csv(TABLES_DIR / "q1_classification_results.csv", index=False)
        save_oof_predictions(TABLES_DIR / "q1_oof_predictions.csv", y1, q1_results)

        best_q1_name_preview = q1_table.iloc[0]["Model"]
        best_q1_oof = q1_results[best_q1_name_preview]["oof_predictions"]
        q1_topk_table = ev.precision_recall_at_topk(y1, best_q1_oof)
        q1_topk_table.to_csv(TABLES_DIR / "q1_precision_recall_at_topk.csv", index=False)
        q1_calib_table = ev.calibration_table(y1, best_q1_oof)
        q1_calib_table.to_csv(TABLES_DIR / "q1_calibration.csv", index=False)
        print(f"      Q1 done in {time.time() - t_q1:.1f}s")
    else:
        print("\n[2/4] Q1: skipped (--tasks), reusing existing outputs ...")
        q1_features = joblib.load(MODELS_DIR / "q1_features.joblib")
        q1_table = pd.read_csv(TABLES_DIR / "q1_classification_results.csv")
        q1_topk_table = pd.read_csv(TABLES_DIR / "q1_precision_recall_at_topk.csv")
        q1_calib_table = pd.read_csv(TABLES_DIR / "q1_calibration.csv")

    # -----------------------------------------------------------------
    q2_results = None
    leaking = df[df[config.TARGET_Q1] == 1].copy()
    if "q2" in args.tasks:
        print("\n[3/4] Q2: time-to-leak regression (leaking wells only, age_days excluded) ...")
        t_q2 = time.time()
        q2_features = usable_features(leaking, [f for f in final_features if f != "age_days"])
        X2, y2, groups2 = leaking[q2_features], leaking[config.TARGET_Q2], leaking[config.GROUP_COL]
        q2_results = cv.run_task_models(X2, y2, groups2, "regression", models.get_registry("regression"), **model_kwargs)
        q2_table = ev.build_regression_table(q2_results, y2)
        print(q2_table.to_string(index=False))
        q2_table.to_csv(TABLES_DIR / "q2_regression_results.csv", index=False)
        save_oof_predictions(TABLES_DIR / "q2_oof_predictions.csv", y2, q2_results)
        print(f"      Q2 done in {time.time() - t_q2:.1f}s ({len(leaking):,} leaking wells)")
    else:
        print("\n[3/4] Q2: skipped (--tasks), reusing existing outputs ...")
        q2_features = joblib.load(MODELS_DIR / "q2_features.joblib")
        q2_table = pd.read_csv(TABLES_DIR / "q2_regression_results.csv")

    # -----------------------------------------------------------------
    all_q3_results = None
    leaking_q3 = leaking.dropna(subset=[config.TARGET_Q3]).copy()
    if "q3" in args.tasks:
        print("\n[4/4] Q3: severity regression (leaking wells with measured flow) ...")
        t_q3 = time.time()
        q3_features = usable_features(leaking_q3, final_features)
        X3, groups3 = leaking_q3[q3_features], leaking_q3[config.GROUP_COL]
        y3_raw = leaking_q3[config.TARGET_Q3].clip(lower=0)

        print("      family (a): log1p target + squared-error models ...")
        y3_log = np.log1p(y3_raw)
        # A linear model (Ridge) extrapolating on collinear features can predict
        # a moderately-off value on the log scale; expm1 back-transformation
        # turns that into an astronomical raw-scale error (e.g. one fold
        # predicting log1p=42 becomes exp(42)=1.7e18) that swamps the whole
        # model's R2 -- not a numerical bug, just log-scale back-transform doing
        # exactly what it's told. Clip the log-scale prediction to a generous
        # +2 above the observed log1p range (~7.4x the observed max flow after
        # exponentiating) before exponentiating, so a few bad-fold predictions
        # still score as badly wrong without making the whole metric meaningless.
        log_clip = float(y3_log.max()) + 2.0
        q3_results_log = cv.run_task_models(X3, y3_log, groups3, "regression", models.get_registry("regression"), **model_kwargs)
        q3_rows = []
        all_q3_results = {}
        for name, res in q3_results_log.items():
            oof_clipped_log = np.clip(res["oof_predictions"], 0, log_clip)
            oof_orig = np.expm1(oof_clipped_log)
            m = ev.regression_metrics(y3_raw, oof_orig)
            q3_rows.append({"Model": name, "Family": "log1p + squared-error", **m})
            all_q3_results[name] = {**res, "oof_predictions_raw_scale": oof_orig}

        print("      family (b): zero-inflated-severity specialists (raw target) ...")
        q3_results_severity = cv.run_task_models(X3, y3_raw, groups3, "severity", models.get_registry("severity"), **model_kwargs)
        for name, res in q3_results_severity.items():
            oof_orig = res["oof_predictions"]
            m = ev.regression_metrics(y3_raw, oof_orig)
            q3_rows.append({"Model": name, "Family": "zero-inflated severity", **m})
            all_q3_results[name] = {**res, "oof_predictions_raw_scale": oof_orig}

        q3_table = pd.DataFrame(q3_rows).sort_values("R2", ascending=False).reset_index(drop=True)
        print(q3_table.to_string(index=False))
        q3_table.to_csv(TABLES_DIR / "q3_regression_results.csv", index=False)
        save_oof_predictions(TABLES_DIR / "q3_oof_predictions.csv", y3_raw,
                              {name: {"oof_predictions": res["oof_predictions_raw_scale"]}
                               for name, res in all_q3_results.items()})
        print(f"      Q3 done in {time.time() - t_q3:.1f}s ({len(leaking_q3):,} wells with measured flow)")
    else:
        print("\n[4/4] Q3: skipped (--tasks), reusing existing outputs ...")
        q3_features = joblib.load(MODELS_DIR / "q3_features.joblib")
        q3_table = pd.read_csv(TABLES_DIR / "q3_regression_results.csv")

    # -----------------------------------------------------------------
    print("\nSaving final models ...")
    best_q1_name = q1_table.iloc[0]["Model"]
    best_q2_name = q2_table.iloc[0]["Model"]
    best_q3_name = q3_table.iloc[0]["Model"]
    best_q3_family = q3_table.iloc[0]["Family"]
    if q1_results is not None:
        joblib.dump(q1_results[best_q1_name]["final_model"], MODELS_DIR / "q1_best_model.joblib")
        joblib.dump(q1_features, MODELS_DIR / "q1_features.joblib")
    if q2_results is not None:
        joblib.dump(q2_results[best_q2_name]["final_model"], MODELS_DIR / "q2_best_model.joblib")
        joblib.dump(q2_features, MODELS_DIR / "q2_features.joblib")
    if all_q3_results is not None:
        joblib.dump(all_q3_results[best_q3_name]["final_model"], MODELS_DIR / "q3_best_model.joblib")
        joblib.dump(q3_features, MODELS_DIR / "q3_features.joblib")
        # The log1p family's saved model predicts on the log1p scale (needs
        # np.expm1 at inference); the severity family predicts raw flow m3/d
        # directly. Recorded so step 5/6 load it correctly.
        with open(MODELS_DIR / "q3_best_model_transform.txt", "w") as f:
            f.write("expm1" if best_q3_family == "log1p + squared-error" else "none")

    best_params_path = TABLES_DIR / "best_params_summary.json"
    best_params_summary = {}
    if best_params_path.exists():
        with open(best_params_path) as f:
            best_params_summary = json.load(f)
    if q1_results is not None:
        best_params_summary["Q1"] = {best_q1_name: q1_results[best_q1_name]["best_params"]}
    if q2_results is not None:
        best_params_summary["Q2"] = {best_q2_name: q2_results[best_q2_name]["best_params"]}
    if all_q3_results is not None:
        best_params_summary["Q3"] = {best_q3_name: all_q3_results[best_q3_name]["best_params"]}
    with open(best_params_path, "w") as f:
        json.dump(best_params_summary, f, indent=2, default=str)

    elapsed = time.time() - t0
    report = render_report(q1_table, q1_topk_table, q1_calib_table, q2_table, q3_table,
                            leaking, leaking_q3, len(df), elapsed)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.1f} min). Report: {REPORT_PATH}")


def render_report(q1_table, q1_topk_table, q1_calib_table, q2_table, q3_table,
                   leaking, leaking_q3, n_rows, elapsed_s) -> str:
    best_q1 = q1_table.iloc[0]
    best_q2 = q2_table.iloc[0]
    best_q3 = q3_table.iloc[0]

    lines = []
    lines.append("# Step 3 -- Classical Machine Learning Report\n")
    lines.append(f"Generated in {elapsed_s:.1f}s ({elapsed_s/60:.1f} min) over {n_rows:,} rows "
                 f"(**full dataset**, no subsample -- full-data training chosen explicitly).\n")

    lines.append("## Model selection\n")
    lines.append(
        "Seven model families were run for Q1/Q2 (plus a dummy baseline), selected from "
        "proposition.txt's full classical-ML list by fitness for this data rather than mechanical "
        "coverage -- see `models.py`'s docstring. **Excluded:** SVM (kernel SVC is O(n^2)-O(n^3), "
        "infeasible at 500k+ rows), Naive Bayes (feature-independence assumption badly violated by "
        "structurally correlated casing/cement features), KNN (curse of dimensionality at 139 "
        "features, plus prohibitive query cost across 5-fold CV at this row count). Q3 additionally "
        "runs a zero-inflated-severity specialist family (Tweedie-loss boosters + a hurdle model) "
        "alongside the standard family -- see the Q3 section.\n"
    )

    lines.append("## Q1 -- Leakage classification (all rows)\n")
    lines.append(q1_table.to_markdown(index=False))
    lines.append(f"\nBest: **{best_q1['Model']}** (AUPRC={best_q1['AUPRC']:.3f} vs. baseline "
                 f"{q1_table[q1_table['Model'].str.contains('Baseline')]['AUPRC'].iloc[0]:.3f}, "
                 f"AUROC={best_q1['AUROC']:.3f}).\n")
    lines.append(f"**Operating-point view for {best_q1['Model']}** -- if only the top-K% riskiest "
                 f"wells (by predicted probability) can be inspected, how many true leakers are caught:\n")
    lines.append(q1_topk_table.to_markdown(index=False))
    lines.append("\n**Calibration** (quantile-binned OOF predictions vs. observed leak frequency, "
                 f"{best_q1['Model']}):\n")
    lines.append(q1_calib_table.to_markdown(index=False))
    lines.append("")

    lines.append("## Q2 -- Time-to-leak regression (leaking wells only, age_days excluded)\n")
    lines.append(f"{len(leaking):,} leaking wells.\n")
    lines.append(q2_table.to_markdown(index=False))
    gate2 = "PASSES" if best_q2["gate_pass"] else "FAILS"
    lines.append(f"\nBest: **{best_q2['Model']}** (R2={best_q2['R2']:.3f}, RMSE={best_q2['RMSE']:.0f} days). "
                 f"MSE < Var(Y) gate: **{gate2}**.\n")

    lines.append("## Q3 -- Severity regression (leaking wells with measured flow)\n")
    lines.append(f"{len(leaking_q3):,} wells with a measured flow value; among them, "
                 f"`inferred_flow_m3d` is 21.9% exact zeros (zero-inflated, not just skewed) -- see "
                 f"`models.py`'s docstring. Two candidate families run side by side: (a) the standard "
                 f"log1p target + squared-error models, (b) zero-inflated-severity specialists "
                 f"(Tweedie-loss LightGBM/XGBoost/CatBoost on the raw target, plus a hurdle "
                 f"P(flow>0) x E[flow|>0] model).\n")
    lines.append(q3_table.to_markdown(index=False))
    gate3 = "PASSES" if best_q3["gate_pass"] else "FAILS"
    lines.append(f"\nBest: **{best_q3['Model']}** ({best_q3['Family']}, R2={best_q3['R2']:.3f}). "
                 f"MSE < Var(Y) gate: **{gate3}**.")
    if not best_q3["gate_pass"]:
        lines.append(
            "\nNo model in either family beats the trivial mean-predicting baseline on severity -- "
            "consistent with the original study's finding that `inferred_flow_m3d` isn't predictable "
            "as a point estimate from the available construction/operation-history features (no "
            "reservoir or fluid-property measurements in this dataset). A ranking-based fallback "
            "(Plan B: `risk_score = P(leak) x predicted_severity`) is the appropriate next step -- "
            "out of scope for this classical-ML stage.\n"
        )

    lines.append("\n## Methodology notes\n")
    lines.append("- Grouped by `License` throughout (5-fold outer CV) -- a well's rows never split "
                 "across train/test.")
    lines.append("- Hyperparameters tuned **once** per tuned model via Optuna (TPE sampler + median "
                 "pruner across grouped inner folds, native early stopping for the GBM libraries during "
                 "tuning trials only), not nested per outer fold -- stays tractable at full-data scale; "
                 "see `cv.py` docstring for the precise trade-off this implies.")
    lines.append("- XGBoost (`device=\"cuda\"`) and CatBoost (`task_type=\"GPU\"`) run on the RTX 4050 "
                 "Laptop GPU; LightGBM/HistGradientBoosting/RandomForest/DecisionTree/LogisticRegression "
                 "run on CPU (LightGBM's GPU backend benchmarked slower here -- it targets the integrated "
                 "Intel GPU via OpenCL, not the NVIDIA card).")
    lines.append("- Full per-model hyperparameters: `tables/best_params_summary.json`. Final models: "
                 "`models/q{1,2,3}_best_model.joblib` (`models/q3_best_model_transform.txt` records "
                 "whether the saved Q3 model's raw `.predict()` output needs `np.expm1` applied).")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
