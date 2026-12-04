"""Step 6 -- Explainable AI: orchestrator / CLI entry point.

Interprets the best CLASSICAL model per task (see model_utils.py's docstring
for why the deep model is out of scope here) with every technique
proposition.txt section 6 lists:
    - Feature importance (native + permutation)          -- global
    - SHAP (summary + per-instance)                       -- global + local
    - LIME (per-instance)                                 -- local
    - Partial Dependence Plots                            -- global

Usage:
    python run_xai.py                  # all three tasks
    python run_xai.py --tasks q1       # just one

Read-only with respect to steps 2/3: loads step 3's saved best models and
step 2's model-ready dataset, no retraining, no --nrows (this stage reasons
about the actual trained model, a row subsample wouldn't change what's being
explained, only shrink the SHAP/PDP background sample sizes below).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

import model_utils as mu  # noqa: E402
import feature_importance as fi  # noqa: E402
import shap_analysis as sa  # noqa: E402
import lime_analysis as la  # noqa: E402
import pdp_analysis as pa  # noqa: E402
import xai_visuals as xv  # noqa: E402

OUTPUTS_DIR = THIS_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_PATH = OUTPUTS_DIR / "xai_report.md"

TASK_LABELS = {"q1": "Q1 -- Leakage classification", "q2": "Q2 -- Time-to-leak regression",
               "q3": "Q3 -- Severity regression"}
SCORING = {"q1": "average_precision", "q2": "r2", "q3": "r2"}


def parse_args():
    p = argparse.ArgumentParser(description="Step 6: Explainable AI")
    p.add_argument("--tasks", nargs="+", default=["q1", "q2", "q3"], choices=["q1", "q2", "q3"])
    p.add_argument("--shap-sample", type=int, default=5000)
    p.add_argument("--pdp-top-n", type=int, default=6)
    return p.parse_args()


def run_task(task: str, args) -> dict:
    print(f"[{task}] loading best model ...")
    model, features = mu.load_best_model(task)
    final_estimator, preprocessing = mu.unwrap_estimator(model)

    X = mu.load_task_data(task, features)
    y = mu.load_target(task)
    groups = mu.load_groups(task)
    # Q3's saved model is one of two families with different output scales
    # (see model_utils.q3_predicts_log_scale's docstring) -- permutation
    # importance's scoring must compare the model's predictions against y on
    # the SAME scale the model actually predicts on, or the importances are
    # meaningless.
    q3_log_scale = task == "q3" and mu.q3_predicts_log_scale()
    y_for_scoring = np.log1p(y) if q3_log_scale else y

    print(f"    {len(X):,} rows, {len(features)} features, model={type(final_estimator).__name__}"
          f"{' (unwrapped from Pipeline)' if preprocessing is not None else ''}"
          f"{' [log1p scale]' if q3_log_scale else ''}")

    X_for_model = pd.DataFrame(preprocessing.transform(X), columns=X.columns, index=X.index) \
        if preprocessing is not None else X

    print(f"    [{task}] native + permutation importance ...")
    native_df = fi.native_importance(final_estimator, list(X.columns))
    perm_df = fi.compute_permutation_importance(model, X, y_for_scoring, groups, SCORING[task])
    perm_df.to_csv(TABLES_DIR / f"{task}_permutation_importance.csv", index=False)
    if native_df is not None:
        native_df.to_csv(TABLES_DIR / f"{task}_native_importance.csv", index=False)
    fig_importance = xv.plot_importance_comparison(native_df, perm_df, FIGURES_DIR, f"{task}_importance.png")

    print(f"    [{task}] SHAP ...")
    shap_summary, shap_values, X_sample, explainer = sa.compute_shap_values(
        final_estimator, X_for_model, sample_n=args.shap_sample
    )
    fig_shap_summary = None
    if shap_summary is not None:
        shap_summary.to_csv(TABLES_DIR / f"{task}_shap_summary.csv", index=False)
        fig_shap_summary = xv.plot_shap_summary(shap_values, X_sample, FIGURES_DIR, f"{task}_shap_summary.png")
    else:
        print(f"    [{task}] SHAP skipped: {explainer}")  # explainer holds the error string in this branch

    print(f"    [{task}] Partial Dependence Plots ...")
    top_features = perm_df["feature"].head(args.pdp_top_n).tolist()
    fig_pdp = None
    try:
        pdp_sample = X_for_model.sample(min(20000, len(X_for_model)), random_state=42)
        fig_pdp = pa.plot_pdp_grid(final_estimator, pdp_sample, top_features, FIGURES_DIR, f"{task}_pdp.png")
    except Exception as e:
        print(f"    [{task}] PDP skipped: {e}")

    print(f"    [{task}] Local explanations (SHAP waterfall + LIME) ...")
    local_figs, local_notes = run_local_explanations(
        task, final_estimator, model, X, X_for_model, y, features, shap_summary, explainer, args
    )

    return {
        "native_df": native_df, "perm_df": perm_df, "shap_summary": shap_summary,
        "fig_importance": fig_importance, "fig_shap_summary": fig_shap_summary, "fig_pdp": fig_pdp,
        "top_features": top_features, "local_figs": local_figs, "local_notes": local_notes,
        "model_name": type(final_estimator).__name__, "n_rows": len(X),
    }


def _extract_base_value(explainer) -> float:
    """TreeExplainer.expected_value is a scalar for regressors but often a
    2-element array/list (one per class) for binary classifiers -- take the
    positive class's, matching shap_analysis._extract_positive_class's
    convention for the values themselves."""
    ev = getattr(explainer, "expected_value", 0.0)
    if isinstance(ev, (list, np.ndarray)):
        return float(np.ravel(ev)[-1])
    return float(ev)


def run_local_explanations(task, final_estimator, model, X, X_for_model, y, features,
                            shap_summary, explainer, args):
    """Two illustrative instances per task: the model's highest-confidence
    prediction, and (for Q1 specifically) a false negative -- the most
    pedagogically useful local-explanation case, showing *why* the model
    missed an actual leak."""
    figs, notes = [], []

    is_classifier = hasattr(model, "predict_proba")
    scores = model.predict_proba(X)[:, 1] if is_classifier else model.predict(X)

    if task == "q1":
        fn_mask = (y.values == 1) & (scores < 0.5)
        candidates = {
            "highest_confidence_leak": int(np.argmax(scores)),
            "false_negative": int(np.where(fn_mask)[0][0]) if fn_mask.any() else None,
        }
    else:
        candidates = {
            "highest_predicted": int(np.argmax(scores)),
            "median_prediction": int(np.argsort(scores)[len(scores) // 2]),
        }

    for label, idx in candidates.items():
        if idx is None:
            notes.append(f"No {label} example found for {task}.")
            continue
        instance = X_for_model.iloc[idx]
        raw_instance = X.iloc[idx]

        if shap_summary is not None:
            try:
                shap_row = sa.explain_instance(explainer, X_for_model.iloc[[idx]])[0]
                base_value = _extract_base_value(explainer)
                fig = xv.plot_shap_waterfall(explainer, shap_row, instance, base_value,
                                              FIGURES_DIR, f"{task}_shap_waterfall_{label}.png")
                figs.append(fig)
            except Exception as e:
                notes.append(f"SHAP waterfall failed for {task}/{label}: {e}")

        try:
            mode = "classification" if is_classifier else "regression"
            lime_explainer, _ = la.build_explainer(X_for_model, mode=mode, random_state=42)
            predict_fn = model.predict_proba if is_classifier else model.predict
            explanation = la.explain_instance(lime_explainer, instance, predict_fn)
            df = la.explanation_to_frame(explanation)
            df.to_csv(TABLES_DIR / f"{task}_lime_{label}.csv", index=False)
            fig = xv.plot_lime_bar(df, FIGURES_DIR, f"{task}_lime_{label}.png",
                                    f"{TASK_LABELS[task]}: LIME -- {label}")
            figs.append(fig)
        except Exception as e:
            notes.append(f"LIME failed for {task}/{label}: {e}")

        notes.append(f"{label}: score={scores[idx]:.3f}, true_value={y.iloc[idx]:.3f}, row_index={idx}")

    return figs, notes


def render_report(results: dict) -> str:
    lines = ["# Step 6 -- Explainable AI Report\n"]
    lines.append(
        "Interprets the best classical model per task (from step 3/5), using native + permutation "
        "feature importance, SHAP (global summary + local waterfalls), LIME (local), and Partial "
        "Dependence Plots (global). Deep model excluded from this stage -- see `model_utils.py`.\n"
    )

    def rel(p):
        return Path(p).relative_to(OUTPUTS_DIR).as_posix() if p else None

    for task, label in TASK_LABELS.items():
        res = results.get(task)
        lines.append(f"## {label}\n")
        if res is None:
            lines.append("Skipped.\n")
            continue

        lines.append(f"Model: **{res['model_name']}**, {res['n_rows']:,} rows.\n")

        lines.append("### Global: feature importance\n")
        lines.append("Top 10 by permutation importance (held-out grouped split):\n")
        lines.append(res["perm_df"].head(10).to_string(index=False))
        if res["fig_importance"]:
            lines.append(f"\n![importance]({rel(res['fig_importance'])})\n")

        lines.append("\n### Global: SHAP summary\n")
        if res["shap_summary"] is not None:
            lines.append(res["shap_summary"].head(10).to_string(index=False))
            if res["fig_shap_summary"]:
                lines.append(f"\n![shap summary]({rel(res['fig_shap_summary'])})\n")
        else:
            lines.append("SHAP unavailable for this model (see console log).\n")

        lines.append("\n### Global: Partial Dependence\n")
        if res["fig_pdp"]:
            lines.append(f"Top {len(res['top_features'])} features by permutation importance: "
                         f"{res['top_features']}\n")
            lines.append(f"![pdp]({rel(res['fig_pdp'])})\n")
        else:
            lines.append("PDP unavailable for this model.\n")

        lines.append("\n### Local: individual prediction explanations\n")
        for note in res["local_notes"]:
            lines.append(f"- {note}")
        for fig in res["local_figs"]:
            lines.append(f"\n![local explanation]({rel(fig)})")
        lines.append("")

    return "\n".join(lines)


def main():
    args = parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for task in args.tasks:
        results[task] = run_task(task, args)

    report = render_report(results)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
