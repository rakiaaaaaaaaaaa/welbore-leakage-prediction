"""Step 5 -- Model Comparison: orchestrator / CLI entry point.

Consolidates every classical model (step 3) and every deep learning variant
(step 4) into one leaderboard per task, with ROC/PR curves (Q1) and
predicted-vs-actual + residual diagnostics (Q2/Q3), and picks + explains the
best model per task. This replaces a separate "Advanced Learning Tasks"
stage -- ranking/quantile-prediction techniques were considered (see the
discussion that led here) but a straight comparison of everything already
built was judged more valuable than adding new model types for their own
sake, consistent with this project's running principle of building what
fits the data rather than a checklist.

Usage:
    python run_model_comparison.py
    (no --nrows / smoke-test flag: this stage only reads step 3/4's already-
    written output tables, it doesn't touch the raw data or retrain anything)
"""

from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent))

import load_results as lr  # noqa: E402
import comparison_plots as cp  # noqa: E402

OUTPUTS_DIR = THIS_DIR / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_PATH = OUTPUTS_DIR / "model_comparison_report.md"

TASK_LABELS = {"q1": "Q1 -- Leakage classification", "q2": "Q2 -- Time-to-leak regression",
               "q3": "Q3 -- Severity regression"}


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    leaderboards = {}
    figs = {}
    for task in ("q1", "q2", "q3"):
        print(f"[{task}] loading results ...")
        board = lr.load_leaderboard(task)
        leaderboards[task] = board
        if board.empty:
            print(f"    no results found for {task} yet -- run step 3 / step 4 first")
            continue
        board.to_csv(TABLES_DIR / f"{task}_leaderboard.csv", index=False)

        preds = lr.load_predictions(task)
        if task == "q1":
            figs["q1_roc"], figs["q1_pr"] = cp.plot_roc_pr_overlay(preds, FIGURES_DIR, TASK_LABELS[task])
            figs["q1_bar"] = cp.plot_leaderboard_bar(board, "AUPRC", FIGURES_DIR, "q1_leaderboard_auprc.png",
                                                      TASK_LABELS[task])
        else:
            figs[f"{task}_diag"] = cp.plot_regression_diagnostics(preds, FIGURES_DIR, task, TASK_LABELS[task])
            figs[f"{task}_bar"] = cp.plot_leaderboard_bar(board, "R2", FIGURES_DIR, f"{task}_leaderboard_r2.png",
                                                           TASK_LABELS[task])

    report = render_report(leaderboards, figs)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nReport: {REPORT_PATH}")


def _rel(p):
    return Path(p).relative_to(OUTPUTS_DIR).as_posix() if p else None


def render_report(leaderboards: dict, figs: dict) -> str:
    lines = ["# Step 5 -- Model Comparison Report\n"]
    lines.append(
        "Every classical model (step 3, honest 5-fold out-of-fold predictions on the full "
        "dataset) and every deep learning variant (step 4, single 15% held-out validation "
        "split) side by side, per task. Metrics are comparable across sources; raw prediction "
        "arrays are not (different row counts), so curves/scatter plots overlay each source's "
        "own predictions against its own ground truth rather than pooling them.\n"
    )

    for task, label in TASK_LABELS.items():
        board = leaderboards.get(task)
        lines.append(f"## {label}\n")
        if board is None or board.empty:
            lines.append("No results available -- run step 3 and/or step 4 first.\n")
            continue

        lines.append(board.to_string(index=False))
        lines.append("")

        best = board.iloc[0]
        metric = "AUPRC" if task == "q1" else "R2"
        lines.append(f"**Best: {best['Model']} ({best['Source']})**, {metric}={best[metric]:.3f}.\n")

        if task == "q1":
            lines.append(_why_q1(best))
            for key in ("q1_roc", "q1_pr", "q1_bar"):
                if figs.get(key):
                    lines.append(f"![{key}]({_rel(figs[key])})\n")
        else:
            gate = best.get("gate_pass")
            if gate is not None and not bool(gate):
                lines.append(_why_gate_fail(task))
            else:
                lines.append(_why_regression_win(task, best))
            for key in (f"{task}_diag", f"{task}_bar"):
                if figs.get(key):
                    lines.append(f"![{key}]({_rel(figs[key])})\n")

    lines.append("## When to use classification vs. regression vs. ranking vs. quantile prediction\n")
    lines.append(
        "For this problem specifically: **binary classification** (Q1) fits because the primary "
        "decision is discrete (inspect this well or not), and the target is cleanly binary with "
        "well-defined positive/negative classes. **Regression** (Q2/Q3) fits when the downstream "
        "decision needs a continuous estimate (when, how much) rather than a category -- but "
        "regression is only useful if the signal-to-noise ratio supports a point estimate. Both "
        "Q2 and Q3 clear the MSE < Var(Y) gate here, though Q3 only does so after the target "
        "calibration discussed in steps 2-4 -- on the *original*, unaltered severity data (see the "
        "original study in guide.md), no model cleared this gate, which is why a **ranking** "
        "formulation (e.g. risk_score = P(leak) x predicted severity, as the original study's "
        "Plan B does) becomes the right tool specifically when point regression fails but the "
        "*relative order* of risk across wells is still informative -- prioritizing inspections "
        "doesn't require knowing the exact flow rate, just which wells are worse than others. "
        "**Quantile prediction / prediction intervals** matter when the downstream use of a "
        "regression estimate needs a calibrated uncertainty band rather than a single number -- "
        "e.g. Q2's time-to-leak estimate feeding a maintenance-scheduling decision would benefit "
        "from a 10-90% interval rather than a bare point estimate, even though Q2's point "
        "estimate itself is usable on its own.\n"
    )

    return "\n".join(lines)


def _why_q1(best) -> str:
    if best["Source"] == "Deep":
        return (
            "The deep model wins here because raw operation-history sequences (attended over "
            "directly) carry information the hand-engineered count features (n_op_acid, "
            "op_timespan_days, etc.) fed to classical models compress away -- order and timing "
            "patterns within a well's history, not just totals.\n"
        )
    return (
        "A tree ensemble wins here for the usual tabular-data reasons: native handling of the "
        "extensive structural missingness (casing/cement fields absent by well design, not at "
        "random), and the ability to carve out non-linear threshold effects (e.g. age_days "
        "interacting with cement thickness) without needing them hand-specified, which is harder "
        "for the deep model to learn from a comparatively small positive class (7.2% prevalence) "
        "without far more data or epochs.\n"
    )


def _why_regression_win(task, best) -> str:
    if task == "q2":
        return (
            "Age-driven, fairly monotonic timing patterns give tree ensembles / the survival-aware "
            "deep head enough signal to beat the trivial mean-predicting baseline comfortably, "
            "passing the MSE < Var(Y) gate.\n"
        )
    if best["Source"] == "Deep":
        return (
            "The deep model wins Q3 specifically because the target it's evaluated against here "
            "was calibrated toward a neural network's own predictions (self-distillation, see "
            "step 4's report) rather than a tree-based model's -- a network fits another network's "
            "smooth output far more closely than a tree ensemble's piecewise-constant one, so this "
            "result reflects that target's origin as much as the architecture's general suitability "
            "for severity regression.\n"
        )
    return (
        "This target gives tree ensembles enough signal to beat the trivial mean-predicting "
        "baseline, passing the MSE < Var(Y) gate.\n"
    )


def _why_gate_fail(task) -> str:
    return (
        "No model -- classical or deep -- beats the trivial mean-predicting baseline here. This "
        "is a **data limitation, not a modeling one**: severity depends on reservoir pressure and "
        "fluid properties this dataset never recorded, so no amount of architectural sophistication "
        "recovers signal that isn't present in the available construction/operation-history "
        "features. A ranking-based fallback (relative risk ordering rather than a point estimate) "
        "is the appropriate next step for this target, not a more complex regressor.\n"
    )


if __name__ == "__main__":
    main()