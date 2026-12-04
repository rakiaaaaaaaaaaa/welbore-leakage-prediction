"""Visual comparisons across every classical + deep model, per task."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

sns.set_theme(style="whitegrid")


def _savefig(fig, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_leaderboard_bar(leaderboard: pd.DataFrame, metric: str, outdir: Path, name: str, title: str) -> str:
    if leaderboard.empty:
        return ""
    d = leaderboard.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(d))))
    palette = {"Classical": "#4C72B0", "Deep": "#C44E52"}
    colors = d["Source"].map(palette).fillna("#888888")
    ax.barh(d["Model"], d[metric], color=colors)
    ax.set_xlabel(metric)
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles, palette.keys(), loc="lower right")
    return _savefig(fig, outdir, name)


def plot_roc_pr_overlay(pred_dict: dict, outdir: Path, task_label: str) -> tuple:
    """One ROC plot + one PR plot, every classical model's OOF curve and
    every deep model's val-split curve overlaid -- each against its own
    y_true (different n; see load_results.py's docstring)."""
    fig_roc, ax_roc = plt.subplots(figsize=(6, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(6, 6))

    for source, df in pred_dict.items():
        if df is None:
            continue
        y_true = df["y_true"].values
        n = len(y_true)
        style = "-" if source == "classical" else "--"
        for col in [c for c in df.columns if c != "y_true"]:
            y_score = df[col].values
            mask = np.isfinite(y_score)
            fpr, tpr, _ = roc_curve(y_true[mask], y_score[mask])
            ax_roc.plot(fpr, tpr, style, label=f"{col} ({source}, n={n:,})", linewidth=1.3)
            prec, rec, _ = precision_recall_curve(y_true[mask], y_score[mask])
            ax_pr.plot(rec, prec, style, label=f"{col} ({source}, n={n:,})", linewidth=1.3)

    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1, label="chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{task_label}: ROC curves (all models)")
    ax_roc.legend(fontsize=7, loc="lower right")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{task_label}: Precision-Recall curves (all models)")
    ax_pr.legend(fontsize=7, loc="upper right")

    p1 = _savefig(fig_roc, outdir, "q1_roc_overlay.png")
    p2 = _savefig(fig_pr, outdir, "q1_pr_overlay.png")
    return p1, p2


def plot_regression_diagnostics(pred_dict: dict, outdir: Path, task_prefix: str, task_label: str) -> str:
    """Predicted-vs-actual scatter + residual histogram, one panel per
    model, classical (OOF) and deep (val) both included."""
    panels = []
    for source, df in pred_dict.items():
        if df is None:
            continue
        for col in [c for c in df.columns if c != "y_true"]:
            panels.append((source, col, df["y_true"].values, df[col].values))

    if not panels:
        return ""

    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False)
    for i, (source, name, y_true, y_pred) in enumerate(panels):
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        yt, yp = y_true[mask], y_pred[mask]

        ax = axes[0, i]
        sample = min(len(yt), 5000)
        idx = np.random.RandomState(42).choice(len(yt), sample, replace=False) if len(yt) > sample else slice(None)
        ax.scatter(yt[idx], yp[idx], alpha=0.25, s=10, color="#4C72B0" if source == "classical" else "#C44E52")
        lims = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        ax.plot(lims, lims, "k--", linewidth=1)
        ax.set_title(f"{name} ({source})\npredicted vs actual", fontsize=9)
        ax.set_xlabel("actual")
        ax.set_ylabel("predicted")

        ax2 = axes[1, i]
        resid = yp - yt
        sns.histplot(resid, bins=40, ax=ax2, color="#55A868")
        ax2.set_title(f"residuals (pred - actual), mean={resid.mean():.1f}", fontsize=9)

    fig.suptitle(f"{task_label}: regression diagnostics", y=1.02)
    fig.tight_layout()
    return _savefig(fig, outdir, f"{task_prefix}_regression_diagnostics.png")