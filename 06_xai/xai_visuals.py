"""Plotting: SHAP summary/waterfall, feature importance bars, LIME bars."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

sns.set_theme(style="whitegrid")


def _savefig(fig, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_shap_summary(shap_values, X_sample, outdir: Path, name: str) -> str:
    shap.summary_plot(shap_values, X_sample, show=False, max_display=25)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.35 * min(len(X_sample.columns), 25) + 2)
    return _savefig(fig, outdir, name)


def plot_shap_waterfall(explainer, shap_values_row, instance: pd.Series, base_value: float,
                         outdir: Path, name: str) -> str:
    explanation = shap.Explanation(
        values=shap_values_row, base_values=base_value, data=instance.values,
        feature_names=list(instance.index),
    )
    shap.plots.waterfall(explanation, show=False, max_display=15)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    return _savefig(fig, outdir, name)


def plot_importance_comparison(native_df, perm_df, outdir: Path, name: str, top_n: int = 20) -> str:
    perm_top = perm_df.head(top_n)
    fig, axes = plt.subplots(1, 2 if native_df is not None else 1,
                              figsize=(14 if native_df is not None else 7, 0.35 * top_n + 1))
    axes = np.atleast_1d(axes)

    sns.barplot(data=perm_top, y="feature", x="importance_mean", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Permutation importance (held-out)")

    if native_df is not None:
        native_top = native_df.set_index("feature").reindex(perm_top["feature"]).reset_index()
        sns.barplot(data=native_top, y="feature", x="native_importance", ax=axes[1], color="#DD8452")
        axes[1].set_title("Native importance (same feature order)")
        axes[1].set_ylabel("")

    fig.tight_layout()
    return _savefig(fig, outdir, name)


def plot_lime_bar(explanation_df: pd.DataFrame, outdir: Path, name: str, title: str) -> str:
    d = explanation_df.sort_values("weight")
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(d) + 1))
    colors = ["#C44E52" if w < 0 else "#55A868" for w in d["weight"]]
    ax.barh(d["rule"], d["weight"], color=colors)
    ax.set_title(title)
    ax.set_xlabel("LIME weight (local linear surrogate)")
    return _savefig(fig, outdir, name)
