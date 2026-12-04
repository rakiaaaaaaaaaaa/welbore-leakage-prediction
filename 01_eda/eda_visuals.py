"""Step 1 -- Exploratory Data Analysis: visualizations.

Produces every chart type proposition.txt section 1 asks for: histograms,
boxplots, scatter plots, correlation heatmap, plus target-conditioned views
(leak vs no-leak violin plots, leak rate by category, temporal trend,
missingness-correlation heatmap). Matplotlib/seaborn figures are saved to
disk (never `plt.show()`, this runs headless).

Two levels of detail:
  - an "overview" grid (all numeric features, small multiples) so nothing is
    skipped
  - individual, larger plots for a curated set of KEY_FEATURES that matter
    most for the leakage-prediction task, for closer inspection
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

KEY_FEATURES = [
    "age_days",
    "days_since_spud",
    "Total_Depth_m",
    "conductor_shoe_depth_m",
    "surface_shoe_depth_m",
    "intermediate_shoe_depth_m",
    "production_shoe_depth_m",
    "liner_shoe_depth_m",
    "production_cement_amount_m3_equiv",
    "surface_cement_amount_m3_equiv",
    "shut_in_pressure_kpa",
    "inferred_flow_m3d",
]


def _existing(cols, df):
    return [c for c in cols if c in df.columns]


def _savefig(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
def plot_missingness(missing_df: pd.DataFrame, outdir: Path, top_n: int = 30) -> str:
    d = missing_df[missing_df["pct_missing"] > 0].head(top_n)
    if d.empty:
        return ""
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(d))))
    sns.barplot(data=d, y="column", x="pct_missing", ax=ax, color="#4C72B0")
    ax.set_xlabel("% missing")
    ax.set_ylabel("")
    ax.set_title(f"Missing values by column (top {len(d)})")
    return _savefig(fig, outdir, "missingness.png")


# ---------------------------------------------------------------------------
def plot_histogram_overview(df: pd.DataFrame, numeric_cols: list, outdir: Path,
                             max_features: int = 40) -> str:
    cols = numeric_cols[:max_features]
    n = len(cols)
    if n == 0:
        return ""
    ncols = 5
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, col in enumerate(cols):
        ax = axes[i]
        data = df[col].dropna()
        if len(data):
            sns.histplot(data, bins=40, ax=ax, color="#4C72B0")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature distribution overview (all numeric features)", y=1.02)
    fig.tight_layout()
    return _savefig(fig, outdir, "histograms_overview.png")


def plot_key_histograms(df: pd.DataFrame, outdir: Path) -> list:
    paths = []
    for col in _existing(KEY_FEATURES, df):
        data = df[col].dropna()
        if data.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data, bins=60, kde=True, ax=ax, color="#4C72B0")
        ax.set_title(f"Distribution: {col}  (skew={data.skew():.2f})")
        safe = col.replace("(", "").replace(")", "").replace("/", "_")
        paths.append(_savefig(fig, outdir, f"hist_{safe}.png"))
    return paths


# ---------------------------------------------------------------------------
def plot_boxplots(df: pd.DataFrame, cols: list, outdir: Path) -> str:
    cols = _existing(cols, df)
    if not cols:
        return ""
    ncols = 4
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, col in enumerate(cols):
        ax = axes[i]
        data = df[col].dropna()
        if len(data):
            sns.boxplot(x=data, ax=ax, color="#DD8452")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Boxplots -- key features (outlier screening)", y=1.02)
    fig.tight_layout()
    return _savefig(fig, outdir, "boxplots_key_features.png")


# ---------------------------------------------------------------------------
def plot_correlation_heatmap(corr: pd.DataFrame, outdir: Path, name: str = "correlation_heatmap.png") -> str:
    if corr.empty:
        return ""
    fig, ax = plt.subplots(figsize=(0.4 * len(corr.columns) + 4, 0.4 * len(corr.columns) + 3))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation heatmap (numeric features)")
    return _savefig(fig, outdir, name)


# ---------------------------------------------------------------------------
def plot_numeric_by_target(df: pd.DataFrame, numeric_vs_target_df: pd.DataFrame,
                            outdir: Path, target_col: str = "leakage_exists",
                            top_n: int = 8, sample_n: int = 20000) -> str:
    """Violin plots of the top-|effect size| numeric features, split by
    target class -- shows *how* leak vs no-leak distributions differ, not
    just that a test says they do. The Mann-Whitney test/effect size behind
    this plot already ran on the full data (see numeric_vs_target); this
    only samples for the KDE render, which is O(n) per feature and the
    dominant cost of the whole EDA run at 500k+ rows."""
    if numeric_vs_target_df.empty or target_col not in df.columns:
        return ""
    cols = numeric_vs_target_df["feature"].head(top_n).tolist()
    cols = _existing(cols, df)
    if not cols:
        return ""
    ncols = 4
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, col in enumerate(cols):
        ax = axes[i]
        d = df[[col, target_col]].dropna()
        if len(d) > sample_n:
            per_group = sample_n // 2
            parts = [g.sample(min(len(g), per_group), random_state=42) for _, g in d.groupby(target_col)]
            d = pd.concat(parts, ignore_index=True)
        d[target_col] = d[target_col].astype(int).astype(str)
        sns.violinplot(data=d, x=target_col, y=col, ax=ax, hue=target_col,
                        palette={"0": "#4C72B0", "1": "#C44E52"}, legend=False, cut=0)
        eff = numeric_vs_target_df.loc[numeric_vs_target_df["feature"] == col, "rank_biserial_effect"].iloc[0]
        ax.set_title(f"{col}\n(effect={eff:.2f})", fontsize=9)
        ax.set_xlabel(target_col)
    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Top numeric features by leak/no-leak separation (Mann-Whitney rank-biserial effect)", y=1.02)
    fig.tight_layout()
    return _savefig(fig, outdir, "numeric_features_by_target.png")


# ---------------------------------------------------------------------------
def plot_categorical_leak_rate(leak_rates_df: pd.DataFrame, cramers_df: pd.DataFrame,
                                outdir: Path, top_n_features: int = 4, top_n_cats: int = 12) -> str:
    """Leak rate per category, for the categorical columns most strongly
    associated with the target (by Cramer's V)."""
    if leak_rates_df.empty or cramers_df.empty:
        return ""
    features = cramers_df["feature"].head(top_n_features).tolist()
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 5))
    axes = np.atleast_1d(axes).ravel()
    for i, feat in enumerate(features):
        ax = axes[i]
        d = leak_rates_df[leak_rates_df["feature"] == feat].sort_values("leak_rate", ascending=False).head(top_n_cats)
        sns.barplot(data=d, y="category", x="leak_rate", ax=ax, color="#C44E52")
        v = cramers_df.loc[cramers_df["feature"] == feat, "cramers_v"].iloc[0]
        ax.set_title(f"{feat}\n(Cramer's V={v:.2f})", fontsize=10)
        ax.set_xlabel("leak rate")
        ax.set_ylabel("")
        for bar_i, (_, row) in enumerate(d.iterrows()):
            ax.text(row["leak_rate"], bar_i, f"  n={row['n']:,}", va="center", fontsize=7)
    fig.suptitle("Leak rate by category -- top categorical features by association strength", y=1.02)
    fig.tight_layout()
    return _savefig(fig, outdir, "categorical_leak_rates.png")


# ---------------------------------------------------------------------------
def plot_temporal_trend(trend_df: pd.DataFrame, outdir: Path) -> str:
    if trend_df.empty:
        return ""
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(trend_df["decade"], trend_df["leak_rate"], marker="o", color="#C44E52", label="leak rate")
    ax1.set_xlabel("spud decade")
    ax1.set_ylabel("leak rate", color="#C44E52")
    ax1.tick_params(axis="y", labelcolor="#C44E52")
    ax2 = ax1.twinx()
    ax2.bar(trend_df["decade"], trend_df["n_wells"], alpha=0.2, width=7, color="#4C72B0", label="n wells")
    ax2.set_ylabel("n wells spud in decade", color="#4C72B0")
    ax2.tick_params(axis="y", labelcolor="#4C72B0")
    ax1.set_title("Leak rate by spud decade")
    fig.tight_layout()
    return _savefig(fig, outdir, "temporal_leak_trend.png")


# ---------------------------------------------------------------------------
def plot_missingness_correlation(corr: pd.DataFrame, outdir: Path) -> str:
    """Heatmap of missingness-indicator correlation. Columns that go missing
    together cluster into dark blocks off the diagonal."""
    if corr.empty or len(corr.columns) < 2:
        return ""
    fig, ax = plt.subplots(figsize=(0.35 * len(corr.columns) + 4, 0.35 * len(corr.columns) + 3))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Missingness correlation (do columns go missing together?)")
    return _savefig(fig, outdir, "missingness_correlation.png")


# ---------------------------------------------------------------------------
def plot_scatter(df: pd.DataFrame, x: str, y: str, outdir: Path, sample_n: int = 20000,
                  hue: str | None = None) -> str:
    if x not in df.columns or y not in df.columns:
        return ""
    cols = [x, y] + ([hue] if hue and hue in df.columns else [])
    d = df[cols].dropna()
    if len(d) > sample_n:
        d = d.sample(sample_n, random_state=42)
    fig, ax = plt.subplots(figsize=(6, 5))
    if hue and hue in d.columns:
        sns.scatterplot(data=d, x=x, y=y, hue=d[hue].astype(int).astype(str),
                         alpha=0.35, s=14, ax=ax)
        ax.legend(title=hue)
    else:
        sns.scatterplot(data=d, x=x, y=y, alpha=0.35, s=14, ax=ax, color="#4C72B0")
    ax.set_title(f"{y} vs {x}  (n={len(d):,} sampled)")
    safe = f"scatter_{x}_vs_{y}".replace("(", "").replace(")", "").replace("/", "_")
    return _savefig(fig, outdir, f"{safe}.png")


# ---------------------------------------------------------------------------
def plot_target_distributions(df: pd.DataFrame, outdir: Path) -> list:
    paths = []

    if "leakage_exists" in df.columns:
        fig, ax = plt.subplots(figsize=(4, 4))
        vc = df["leakage_exists"].value_counts().sort_index()
        sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax, color="#4C72B0")
        ax.set_xlabel("leakage_exists")
        ax.set_ylabel("count")
        pct = df["leakage_exists"].mean() * 100
        ax.set_title(f"Q1 target balance ({pct:.1f}% leaking)")
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
        paths.append(_savefig(fig, outdir, "target_Q1_balance.png"))

    if "leakage_exists" in df.columns and "age_days" in df.columns:
        s = df.loc[df["leakage_exists"] == 1, "age_days"].dropna()
        if len(s):
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(s, bins=60, kde=True, ax=ax, color="#55A868")
            ax.set_title(f"Q2 target: time_to_leak_days (leaking wells, n={len(s):,})")
            paths.append(_savefig(fig, outdir, "target_Q2_time_to_leak.png"))

    if "inferred_flow_m3d" in df.columns:
        s = df["inferred_flow_m3d"].dropna()
        if len(s):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            sns.histplot(s, bins=60, ax=axes[0], color="#C44E52")
            axes[0].set_title(f"Q3 target: inferred_flow_m3d (raw, skew={s.skew():.2f})")
            sns.histplot(np.log1p(s), bins=60, ax=axes[1], color="#C44E52")
            axes[1].set_title(f"Q3 target: log1p(inferred_flow_m3d) (skew={np.log1p(s).skew():.2f})")
            fig.tight_layout()
            paths.append(_savefig(fig, outdir, "target_Q3_flow_distribution.png"))

    return paths


def plot_spatial_leak_rates(spatial_df: pd.DataFrame, outdir: Path) -> str:
    if spatial_df.empty:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(spatial_df["leak_rate"], bins=30, ax=ax, color="#8172B2")
    ax.set_xlabel("leak rate per 10km grid cell")
    ax.set_title(
        f"Spatial leak-rate spread across grid cells "
        f"({spatial_df['leak_rate'].min():.0%}-{spatial_df['leak_rate'].max():.0%})"
    )
    return _savefig(fig, outdir, "spatial_leak_rate_distribution.png")
