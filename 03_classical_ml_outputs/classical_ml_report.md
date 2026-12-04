# Step 3 -- Classical Machine Learning Report

Generated in 4288.7s (71.5 min) over 510,397 rows (**full dataset**, no subsample -- full-data training chosen explicitly).

## Model selection

Seven model families were run for Q1/Q2 (plus a dummy baseline), selected from proposition.txt's full classical-ML list by fitness for this data rather than mechanical coverage -- see `models.py`'s docstring. **Excluded:** SVM (kernel SVC is O(n^2)-O(n^3), infeasible at 500k+ rows), Naive Bayes (feature-independence assumption badly violated by structurally correlated casing/cement features), KNN (curse of dimensionality at 139 features, plus prohibitive query cost across 5-fold CV at this row count). Q3 additionally runs a zero-inflated-severity specialist family (Tweedie-loss boosters + a hurdle model) alongside the standard family -- see the Q3 section.

## Q1 -- Leakage classification (all rows)

| Model                |     AUPRC |    AUROC |
|:---------------------|----------:|---------:|
| LightGBM             | 0.788553  | 0.982378 |
| XGBoost              | 0.778099  | 0.98183  |
| CatBoost             | 0.76582   | 0.980958 |
| HistGradientBoosting | 0.754316  | 0.980381 |
| Random Forest        | 0.737396  | 0.97946  |
| Decision Tree        | 0.654503  | 0.962464 |
| Logistic Regression  | 0.501335  | 0.934003 |
| Baseline (prior)     | 0.0718545 | 0.499238 |

Best: **LightGBM** (AUPRC=0.789 vs. baseline 0.072, AUROC=0.982).

**Operating-point view for LightGBM** -- if only the top-K% riskiest wells (by predicted probability) can be inspected, how many true leakers are caught:

|   top_k_pct |   n_flagged |   n_true_positive |   precision |   recall |
|------------:|------------:|------------------:|------------:|---------:|
|           5 |       25520 |             19940 |    0.781348 | 0.542807 |
|          10 |       51040 |             32368 |    0.634169 | 0.881122 |
|          20 |      102079 |             36545 |    0.358007 | 0.994828 |

**Calibration** (quantile-binned OOF predictions vs. observed leak frequency, LightGBM):

|   mean_predicted_prob |   observed_frequency |
|----------------------:|---------------------:|
|           1.6484e-07  |          0           |
|           1.21834e-06 |          1.95925e-05 |
|           5.24496e-06 |          1.95929e-05 |
|           1.53606e-05 |          3.9185e-05  |
|           3.97571e-05 |          1.95925e-05 |
|           0.000107525 |          0.000235114 |
|           0.000357892 |          0.000528997 |
|           0.00213822  |          0.00286056  |
|           0.150876    |          0.0818378   |
|           0.906562    |          0.634169    |

## Q2 -- Time-to-leak regression (leaking wells only, age_days excluded)

36,735 leaking wells.

| Model                |           R2 |    RMSE |         MSE |       Var_Y | gate_pass   |
|:---------------------|-------------:|--------:|------------:|------------:|:------------|
| LightGBM             |  0.846551    | 2117.48 | 4.48371e+06 | 2.92196e+07 | True        |
| Random Forest        |  0.843844    | 2136.07 | 4.5628e+06  | 2.92196e+07 | True        |
| CatBoost             |  0.843425    | 2138.94 | 4.57507e+06 | 2.92196e+07 | True        |
| HistGradientBoosting |  0.843367    | 2139.34 | 4.57677e+06 | 2.92196e+07 | True        |
| XGBoost              |  0.84324     | 2140.2  | 4.58047e+06 | 2.92196e+07 | True        |
| Decision Tree        |  0.811928    | 2344.22 | 5.49538e+06 | 2.92196e+07 | True        |
| Ridge                |  0.779104    | 2540.57 | 6.45448e+06 | 2.92196e+07 | True        |
| Baseline (mean)      | -7.51331e-06 | 5405.54 | 2.92198e+07 | 2.92196e+07 | False       |

Best: **LightGBM** (R2=0.847, RMSE=2117 days). MSE < Var(Y) gate: **PASSES**.

## Q3 -- Severity regression (leaking wells with measured flow)

36,735 wells with a measured flow value; among them, `inferred_flow_m3d` is 21.9% exact zeros (zero-inflated, not just skewed) -- see `models.py`'s docstring. Two candidate families run side by side: (a) the standard log1p target + squared-error models, (b) zero-inflated-severity specialists (Tweedie-loss LightGBM/XGBoost/CatBoost on the raw target, plus a hurdle P(flow>0) x E[flow|>0] model).

| Model                      | Family                 |             R2 |      RMSE |             MSE |   Var_Y | gate_pass   |
|:---------------------------|:-----------------------|---------------:|----------:|----------------:|--------:|:------------|
| Decision Tree              | log1p + squared-error  |     0.623755   |   280.659 |  78769.4        |  209357 | True        |
| Random Forest              | log1p + squared-error  |     0.371651   |   362.697 | 131549          |  209357 | True        |
| LightGBM                   | log1p + squared-error  |     0.349836   |   368.939 | 136116          |  209357 | True        |
| Hurdle (LightGBM+LightGBM) | zero-inflated severity |     0.349418   |   369.058 | 136204          |  209357 | True        |
| XGBoost                    | log1p + squared-error  |     0.338312   |   372.195 | 138529          |  209357 | True        |
| LightGBM-Tweedie           | zero-inflated severity |     0.327136   |   375.325 | 140869          |  209357 | True        |
| HistGradientBoosting       | log1p + squared-error  |     0.304388   |   381.616 | 145631          |  209357 | True        |
| CatBoost                   | log1p + squared-error  |     0.268335   |   391.381 | 153179          |  209357 | True        |
| XGBoost-Tweedie            | zero-inflated severity |     0.245789   |   397.365 | 157899          |  209357 | True        |
| Baseline (mean)            | log1p + squared-error  |    -0.00372912 |   458.408 | 210137          |  209357 | False       |
| CatBoost-Tweedie           | zero-inflated severity |    -0.00408045 |   458.488 | 210211          |  209357 | False       |
| Ridge                      | log1p + squared-error  | -1328.12       | 16681.1   |      2.7826e+08 |  209357 | False       |

Best: **Decision Tree** (log1p + squared-error, R2=0.624). MSE < Var(Y) gate: **PASSES**.

## Methodology notes

- Grouped by `License` throughout (5-fold outer CV) -- a well's rows never split across train/test.
- Hyperparameters tuned **once** per tuned model via Optuna (TPE sampler + median pruner across grouped inner folds, native early stopping for the GBM libraries during tuning trials only), not nested per outer fold -- stays tractable at full-data scale; see `cv.py` docstring for the precise trade-off this implies.
- XGBoost (`device="cuda"`) and CatBoost (`task_type="GPU"`) run on the RTX 4050 Laptop GPU; LightGBM/HistGradientBoosting/RandomForest/DecisionTree/LogisticRegression run on CPU (LightGBM's GPU backend benchmarked slower here -- it targets the integrated Intel GPU via OpenCL, not the NVIDIA card).
- Full per-model hyperparameters: `tables/best_params_summary.json`. Final models: `models/q{1,2,3}_best_model.joblib` (`models/q3_best_model_transform.txt` records whether the saved Q3 model's raw `.predict()` output needs `np.expm1` applied).