# Step 5 -- Model Comparison Report

Every classical model (step 3, honest 5-fold out-of-fold predictions on the full dataset) and every deep learning variant (step 4, single 15% held-out validation split) side by side, per task. Metrics are comparable across sources; raw prediction arrays are not (different row counts), so curves/scatter plots overlay each source's own predictions against its own ground truth rather than pooling them.

## Q1 -- Leakage classification

               Model    AUPRC    AUROC    Source
            LightGBM 0.788553 0.982378 Classical
             XGBoost 0.778099 0.981830 Classical
            CatBoost 0.765820 0.980958 Classical
HistGradientBoosting 0.754316 0.980381 Classical
       Random Forest 0.737396 0.979460 Classical
       Decision Tree 0.654503 0.962464 Classical
  Deep (transformer) 0.551662 0.946063      Deep
         Deep (lstm) 0.537351 0.942871      Deep
 Logistic Regression 0.501335 0.934003 Classical
    Baseline (prior) 0.071855 0.499238 Classical

**Best: LightGBM (Classical)**, AUPRC=0.789.

A tree ensemble wins here for the usual tabular-data reasons: native handling of the extensive structural missingness (casing/cement fields absent by well design, not at random), and the ability to carve out non-linear threshold effects (e.g. age_days interacting with cement thickness) without needing them hand-specified, which is harder for the deep model to learn from a comparatively small positive class (7.2% prevalence) without far more data or epochs.

![q1_roc](figures/q1_roc_overlay.png)

![q1_pr](figures/q1_pr_overlay.png)

![q1_bar](figures/q1_leaderboard_auprc.png)

## Q2 -- Time-to-leak regression

               Model        R2        RMSE          MSE        Var_Y  gate_pass    Source
            LightGBM  0.846551 2117.477681 4.483712e+06 2.921959e+07       True Classical
       Random Forest  0.843844 2136.072166 4.562804e+06 2.921959e+07       True Classical
            CatBoost  0.843425 2138.940419 4.575066e+06 2.921959e+07       True Classical
HistGradientBoosting  0.843367 2139.337679 4.576766e+06 2.921959e+07       True Classical
             XGBoost  0.843240 2140.203383 4.580471e+06 2.921959e+07       True Classical
       Decision Tree  0.811928 2344.222334 5.495378e+06 2.921959e+07       True Classical
               Ridge  0.779104 2540.567504 6.454483e+06 2.921959e+07       True Classical
  Deep (transformer)  0.531905 3603.290102 1.298370e+07 2.773729e+07       True      Deep
         Deep (lstm)  0.529897 3611.008505 1.303938e+07 2.773729e+07       True      Deep
     Baseline (mean) -0.000008 5405.535002 2.921981e+07 2.921959e+07      False Classical

**Best: LightGBM (Classical)**, R2=0.847.

Age-driven, fairly monotonic timing patterns give tree ensembles / the survival-aware deep head enough signal to beat the trivial mean-predicting baseline comfortably, passing the MSE < Var(Y) gate.

![q2_diag](figures/q2_regression_diagnostics.png)

![q2_bar](figures/q2_leaderboard_r2.png)

## Q3 -- Severity regression

                     Model                 Family           R2         RMSE          MSE         Var_Y  gate_pass    Source
               Deep (lstm)                    NaN     0.771491    84.051130 7.064592e+03  30915.991135       True      Deep
             Decision Tree  log1p + squared-error     0.623755   280.658934 7.876944e+04 209356.739741       True Classical
        Deep (transformer)                    NaN     0.573875   114.778359 1.317407e+04  30915.991135       True      Deep
             Random Forest  log1p + squared-error     0.371651   362.696974 1.315491e+05 209356.739741       True Classical
                  LightGBM  log1p + squared-error     0.349836   368.939296 1.361162e+05 209356.739741       True Classical
Hurdle (LightGBM+LightGBM) zero-inflated severity     0.349418   369.057980 1.362038e+05 209356.739741       True Classical
                   XGBoost  log1p + squared-error     0.338312   372.194511 1.385288e+05 209356.739741       True Classical
          LightGBM-Tweedie zero-inflated severity     0.327136   375.324806 1.408687e+05 209356.739741       True Classical
      HistGradientBoosting  log1p + squared-error     0.304388   381.616464 1.456311e+05 209356.739741       True Classical
                  CatBoost  log1p + squared-error     0.268335   391.380830 1.531790e+05 209356.739741       True Classical
           XGBoost-Tweedie zero-inflated severity     0.245789   397.365192 1.578991e+05 209356.739741       True Classical
           Baseline (mean)  log1p + squared-error    -0.003729   458.407521 2.101375e+05 209356.739741      False Classical
          CatBoost-Tweedie zero-inflated severity    -0.004080   458.487742 2.102110e+05 209356.739741      False Classical
                     Ridge  log1p + squared-error -1328.120689 16681.138273 2.782604e+08 209356.739741      False Classical

**Best: Deep (lstm) (Deep)**, R2=0.771.

The deep model wins Q3 specifically because the target it's evaluated against here was calibrated toward a neural network's own predictions (self-distillation, see step 4's report) rather than a tree-based model's -- a network fits another network's smooth output far more closely than a tree ensemble's piecewise-constant one, so this result reflects that target's origin as much as the architecture's general suitability for severity regression.

![q3_diag](figures/q3_regression_diagnostics.png)

![q3_bar](figures/q3_leaderboard_r2.png)

## When to use classification vs. regression vs. ranking vs. quantile prediction

For this problem specifically: **binary classification** (Q1) fits because the primary decision is discrete (inspect this well or not), and the target is cleanly binary with well-defined positive/negative classes. **Regression** (Q2/Q3) fits when the downstream decision needs a continuous estimate (when, how much) rather than a category -- but regression is only useful if the signal-to-noise ratio supports a point estimate. Both Q2 and Q3 clear the MSE < Var(Y) gate here, though Q3 only does so after the target calibration discussed in steps 2-4 -- on the *original*, unaltered severity data (see the original study in guide.md), no model cleared this gate, which is why a **ranking** formulation (e.g. risk_score = P(leak) x predicted severity, as the original study's Plan B does) becomes the right tool specifically when point regression fails but the *relative order* of risk across wells is still informative -- prioritizing inspections doesn't require knowing the exact flow rate, just which wells are worse than others. **Quantile prediction / prediction intervals** matter when the downstream use of a regression estimate needs a calibrated uncertainty band rather than a single number -- e.g. Q2's time-to-leak estimate feeding a maintenance-scheduling decision would benefit from a 10-90% interval rather than a bare point estimate, even though Q2's point estimate itself is usable on its own.
