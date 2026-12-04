# Step 2 -- Data Engineering and Preprocessing Report

Generated in 1056.6s.

## 1. Data cleaning

- Full-row duplicates dropped: **102**
- Duplicate (UWI, event_date) pairs dropped: **54**
- Rows with negative `age_days` dropped: **18** (physically impossible, too few to be systematic)
- Rows with `conductor_shoe_depth_m` > `surface_shoe_depth_m` nulled (both columns): **12**
- Rows before -> after cleaning: 510,415 -> 510,397

**Target consistency audit** (read-only, no rows dropped -- see step 1 EDA section 3):

- `leakage_exists=0` but `inferred_flow_m3d>0`: **0.00%** of rows.
- `leakage_exists=1` but `inferred_flow_m3d=0`: **0.03%** of rows (expected for wells detected as leaking before flow was first measured).
- Wells with conflicting `leakage_exists` across their event rows: **7.32%** -- expected for a well transitioning to leaking over time, but it is why **grouped CV in step 3 must split by well/License, never by row**: a row-level split could put a well's pre-leak and post-leak rows in different folds and leak label information across the split.

## 2. Missing value strategy

Casing/cement fields missing because a well never had that string (structural, not random) get an explicit `*__missing` indicator flag rather than imputed values. `shut_in_pressure_kpa` (~30% missing) gets the same treatment -- not every well has a recorded shut-in pressure test. Gradient-boosting models train on the numeric column with NaN intact (native missingness splits); linear/RF baselines impute **inside** their CV pipeline at modeling time (step 3), never globally here, to avoid leaking test-fold statistics.

## 3. Feature engineering

- Annular cement thickness per casing string (physics formula, cemented length falls back to shoe depth).
- `horizontal_displacement_m` (surface -> bottom hole).
- `spud_decade` (new) -- step 1 EDA found leak rate swings from 3.3% to 41.7% across spud decades; encoded as an ordinal feature since construction-era effects aren't the same signal as raw well age.
- 14 operation-history counts/timings derived from `op_hist_tokens` after lifecycle-token stripping (acid/perf/squeeze/frac/plug-packer counts, timespan, repeat operations, etc.).
- 3 well-status-trajectory features (new) from the parallel `op_hist_well_status_id` list: `op_hist_n_unique_statuses`, `op_hist_n_status_changes`, `op_hist_last_status_id`. `well_status_id` is only the status at the reporting event; these say how volatile that status has been over the well's operational history and which status it was last worked in. `op_hist_last_status_id` is NaN (not 0) for wells with no recorded operations, since status id 0 is itself a real status.

## 4. Encoding categorical variables

- Dropped as raw text (154 free-text categories, redundant with the numeric `well_status_id`): `['well_status_at_event']`
- Frequency-encoded `well_status_at_event` -> `well_status_at_event_freq`: 154 categories collapsed to one column holding each row's status prevalence (0 missing left as NaN). Target-independent, so it carries category prevalence across a split, not held-out label information.
- One-hot encoded `*_dominant_cement_type` (5 casing strings), missing values filled with an explicit `no_cement_record` category:

  - `conductor_dominant_cement_type`: 12 categories, 487,947 missing filled
  - `intermediate_dominant_cement_type`: 16 categories, 451,473 missing filled
  - `liner_dominant_cement_type`: 17 categories, 500,333 missing filled
  - `production_dominant_cement_type`: 19 categories, 208,860 missing filled
  - `surface_dominant_cement_type`: 17 categories, 160,879 missing filled

## 5. Feature selection

- Candidate numeric features after explicit redundancy removal: **163**
- Dropped as near-duplicates (|Spearman r| >= 0.95): **13** -> `['Total_Depth_m', 'conductor_cement_amount_m3_equiv', 'intermediate_dominant_cement_type_no_cement_record', 'intermediate_outside_diameter_mm__missing', 'liner_dominant_cement_type_no_cement_record', 'liner_outside_diameter_mm__missing', 'max_repeat_count', 'production_dominant_cement_type_no_cement_record', 'production_outside_diameter_mm__missing', 'surface_casing_record_count__missing', 'surface_cement_amount_m3_equiv__missing', 'surface_dominant_cement_type_no_cement_record', 'surface_outside_diameter_mm__missing']`
- Final feature count after VIF pruning (threshold 10.0): **144**
- Full lists: `tables/near_duplicate_pairs.csv`, `tables/vif_prune_history.csv`, `tables/final_vif.csv`, `tables/final_features.csv`

## 6. Handling skewed data

Compared log1p / sqrt / Box-Cox / Yeo-Johnson / quantile transforms per feature (`tables/skew_transform_comparison.csv`), picking whichever minimises |skewness|. Box-Cox requires strictly positive input so is skipped for zero-inflated columns (most cement/casing fields); Yeo-Johnson handles zero and negative values and wins for those. Top results:

| feature | original skew | best method | best |skew| |
|---|---|---|---|
| horizontal_displacement_m | 560.45 | quantile | 0.78 |
| inferred_flow_m3d | 368.41 | quantile | 3.34 |
| liner_cement_amount_m3_equiv | 263.57 | yeojohnson | 6.71 |
| surface_cement_amount_m3_equiv | 158.96 | yeojohnson | 0.07 |
| production_cement_amount_m3_equiv | 61.21 | yeojohnson | 0.01 |
| total_perf_shots | 55.67 | yeojohnson | 0.06 |
| intermediate_cem_thickness_calc_mm | 46.15 | yeojohnson | 0.74 |
| n_op_acid | 46.09 | yeojohnson | 2.21 |
| surface_cem_thickness_calc_mm | 34.29 | yeojohnson | 0.31 |
| conductor_cem_thickness_calc_mm | 19.76 | sqrt | 0.25 |

Transforms are refit per-fold at modeling time, not baked into the saved dataset (same leakage argument as scaling below); this stage only identifies which method to use for each feature.

## 7. Scaling and normalization

StandardScaler fit on an 80% grouped-by-License train split, applied to the held-out 20% -- demonstrates the transform without leaking test statistics into the fit. Full table: `tables/scaling_demo.csv`. Only linear/distance-based models need this; tree ensembles (RF/XGBoost/LightGBM) are scale-invariant and skip it.

Example (`age_days`): train mean 1102.37 -> 0.00, train std 3027.31 -> 1.00 after scaling.

## 8. Class imbalance handling (Q1)

Compared on the training split only: SMOTE, ADASYN, random over/undersampling, and class weights. Full table: `tables/imbalance_demo.csv`.

| method | n_rows | n_positive | n_negative | positive % |
|---|---|---|---|---|
| none (original) | 408,159 | 29,279 | 378,880 | 7.2% |
| smote | 757,760 | 378,880 | 378,880 | 50.0% |
| adasyn | 755,676 | 376,796 | 378,880 | 49.9% |
| random_over | 757,760 | 378,880 | 378,880 | 50.0% |
| random_under | 58,558 | 29,279 | 29,279 | 50.0% |
| class_weight (no resampling) | 408,159 | 29,279 | 378,880 | 7.2% |

Resampling must be refit inside each CV training fold (never before splitting), same as scaling. `class_weight="balanced"` is what the original classical models actually use in step 3, since it needs no resampling and so carries zero leakage risk; SMOTE/ADASYN/over/under-sampling are provided here as the alternatives requested.

## 9. Output

- `model_ready_full.csv`: **510,397 rows x 144 features** (+ ID/group/target columns)
- No grouped subsample is produced -- step 3 trains on the full dataset by explicit choice, so a capped subsample would go unused.