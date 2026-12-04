# Step 1 -- Exploratory Data Analysis Report

Generated in 115.9s over 510,469 rows x 75 columns.

## 1. Dataset overview

- Rows: **510,469**, Columns: **75**
- Memory footprint (loaded): **659.8 MB**
- Unique wells (UWI): **408,864**
- Column dtypes: {'float64': 38, 'str': 32, 'int64': 5}

## 2. Missing values, duplicates, inconsistencies

- Full-row duplicates: **0**
- Duplicate (UWI, event_date) pairs: **54**
- Average event-rows per well: **1.25** (this is an event-level export, not one-row-per-well)
- Inconsistencies detected:
  - `negative_age_days`: 18
  - `conductor_deeper_than_surface_shoe`: 12

**Top columns by % missing:**

| column | dtype | % missing |
|---|---|---|
| liner_dominant_cement_type | str | 98.03% |
| liner_cement_types | str | 98.03% |
| conductor_cement_types | str | 95.60% |
| conductor_dominant_cement_type | str | 95.60% |
| conductor_shoe_depth_m | float64 | 95.40% |
| conductor_outside_diameter_mm | float64 | 95.40% |
| liner_shoe_depth_m | float64 | 91.19% |
| liner_outside_diameter_mm | float64 | 91.19% |
| intermediate_cement_types | str | 88.45% |
| intermediate_dominant_cement_type | str | 88.45% |
| report_date | str | 88.31% |
| intermediate_shoe_depth_m | float64 | 87.69% |
| intermediate_outside_diameter_mm | float64 | 87.69% |
| production_dominant_cement_type | str | 40.92% |
| production_cement_types | str | 40.92% |

![missingness](figures/missingness.png)

## 3. Descriptive statistics

Full table: `tables/descriptive_statistics.csv`. Categorical column summary: `tables/categorical_summary.csv`.

![histograms overview](figures/histograms_overview.png)

## 4. Target distributions

- **Q1 (leakage_exists)**: 7.21% positive class -> strongly imbalanced, needs class-weighting / resampling in modeling.
- **Q2 (time_to_leak_days, leaking wells only, n=36,802)**: mean=5668d, median=4398d, skew=1.28.
- **Q3 (inferred_flow_m3d, n=510,462)**: mean=5.4, median=0.0, skew=65.39 -> heavily right-skewed, log1p transform recommended before regression.

![target distribution](figures/target_Q1_balance.png)

![target distribution](figures/target_Q2_time_to_leak.png)

![target distribution](figures/target_Q3_flow_distribution.png)

- Spatial leak rate varies from **0.0%** to **60.0%** across 10km grid cells -> location carries real signal despite weak straight-line coordinate correlation.

![spatial leak rate](figures/spatial_leak_rate_distribution.png)

## 5. Outliers / anomalies (Tukey IQR fences)

| feature | % outliers | lower fence | upper fence |
|---|---|---|---|
| age_days | 30.16% | 51.50 | 159.50 |
| days_since_spud | 30.16% | 51.50 | 159.50 |
| production_casing_record_count | 24.40% | 1.00 | 1.00 |
| conductor_outside_diameter_mm | 18.34% | 177.80 | 177.80 |
| production_outside_diameter_mm | 16.34% | 76.20 | 177.80 |
| intermediate_casing_record_count | 12.43% | 0.00 | 0.00 |
| intermediate_cement_amount_m3_equiv | 12.19% | 0.00 | 0.00 |
| surface_shoe_depth_m | 9.54% | -68.50 | 447.50 |
| production_cement_amount_m3_equiv | 9.18% | -32.08 | 53.46 |
| liner_casing_record_count | 8.90% | 0.00 | 0.00 |

Full table: `tables/outlier_report.csv`. These are *candidate* outliers under a standard 1.5xIQR fence; given several features (flow, cement volumes) are physically right-skewed rather than erroneous, they are flagged for review in preprocessing (step 2), not dropped automatically.

![boxplots](figures/boxplots_key_features.png)

## 6. Skewed features and why they matter

Skewness beyond |1.0| distorts models that assume roughly symmetric, homoscedastic residuals (linear/logistic regression, LDA, distance-based methods like KNN and SVM with RBF kernels): the tail dominates the loss function, coefficients get pulled toward outliers, and standard errors / p-values become unreliable. Tree-based models (Random Forest, XGBoost, LightGBM) split on rank order and are largely invariant to monotonic skew, but severe skew still concentrates split points in the sparse tail region, which can starve the model of signal there. For heavily skewed *targets* specifically (e.g. `inferred_flow_m3d`), skew also means a plain MSE loss is dominated by the few largest values, which is why a log1p transform is standard before regression.

**15 numeric features exceed |skew| > 1.0:**

| feature | skewness |
|---|---|
| conductor_cement_amount_m3_equiv | 402.07 |
| liner_cement_amount_m3_equiv | 263.59 |
| intermediate_cement_amount_m3_equiv | 185.46 |
| surface_cement_amount_m3_equiv | 158.97 |
| inferred_flow_m3d | 65.39 |
| production_cement_amount_m3_equiv | 61.21 |
| conductor_shoe_depth_m | 49.13 |
| shut_in_pressure_kpa | 18.42 |
| conductor_casing_record_count | 4.31 |
| days_since_spud | 3.94 |
| age_days | 3.94 |
| liner_casing_record_count | 3.69 |
| leakage_exists | 3.31 |
| surface_casing_record_count | -3.09 |
| conductor_outside_diameter_mm | 3.04 |

Full table: `tables/skewed_features.csv`.

## 7. Correlation structure

Spearman correlation matrix (robust to skew) over all numeric features: `tables/correlation_matrix_spearman.csv`.

![correlation heatmap](figures/correlation_heatmap.png)

![pairplot](figures/pairplot_key_features.png)

![scatter_age_vs_flow](figures/scatter_age_days_vs_inferred_flow_m3d.png)

![scatter_depth_vs_cement](figures/scatter_Total_Depth_m_vs_production_cement_amount_m3_equiv.png)

![scatter_pressure_vs_flow](figures/scatter_shut_in_pressure_kpa_vs_inferred_flow_m3d.png)

## 8. Carry-forward notes for Step 2 (Preprocessing)

- Class imbalance on Q1 (~7% positive) -> class weights / SMOTE-family resampling.
- `inferred_flow_m3d` (Q3) is heavily right-skewed -> log1p before regression, back-transform at evaluation.
- Casing/cement fields have structural missingness (string not present on that well) -> encode as `*__missing` indicator flags rather than naive imputation.
- `op_hist_*` columns are stringified lists parsed separately in the feature-engineering stage, not treated as scalar features here.
- Redundant location encodings (lat/long vs UTM vs DLS bounds/metes) identified for pruning in feature selection.