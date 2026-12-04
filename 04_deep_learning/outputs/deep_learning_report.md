# Step 4 -- Deep Learning Report

Generated in 1017.8s (17.0 min) over 510,397 rows (full dataset, single grouped 85/15 train/val split, device=cuda).

## Architecture

Shared-trunk multi-task model (`WellLeakageMTL`): MLP tabular encoder + a swappable operation-history sequence encoder (LSTM or Transformer with multi-head self-attention), concatenated into a shared representation feeding three heads -- Q1 (focal-loss classification), Q2 (discrete-time survival, trained on *all* wells including right-censored non-leaking ones), Q3 (hurdle: BCE for P(flow>0) + masked MSE on log1p(flow) for the nonzero subset -- `inferred_flow_m3d` among leaking wells is 21.9% exact zeros; matches step 3's winning classical model and the reference architecture in `../14_imputation_and generation/tabular_transformer.py`; replaced an earlier Tweedie-loss head that was persistently unstable in this multi-task setting, see losses.py). `age_days` bypasses the shared trunk and is patched into the Q1/Q3 heads only, since it *is* the Q2 target for leaking wells. Task losses combined via Kendall uncertainty weighting (no manually tuned task weights).

## Q1 -- Leakage classification

             Model    AUPRC    AUROC
Deep (transformer) 0.551662 0.946063
       Deep (lstm) 0.537351 0.942871

Best classical model (step 3): **LightGBM** (AUPRC=0.789).
Best deep variant **trails** the best classical model by -0.237 AUPRC.

## Q2 -- Time-to-leak (survival head, evaluated on leaking wells)

             Model       R2        RMSE          MSE        Var_Y  gate_pass
Deep (transformer) 0.531905 3603.290102 1.298370e+07 2.773729e+07       True
       Deep (lstm) 0.529897 3611.008505 1.303938e+07 2.773729e+07       True

Best classical model (step 3): **LightGBM** (R2=0.847, gate PASS).
Best deep variant **trails** the best classical model by -0.315 R2.

## Q3 -- Severity (hurdle: P(flow>0) x E[flow|flow>0], evaluated on measured-flow wells)

             Model       R2       RMSE          MSE        Var_Y  gate_pass
       Deep (lstm) 0.771491  84.051130  7064.592398 30915.991135       True
Deep (transformer) 0.573875 114.778359 13174.071680 30915.991135       True

Best classical model (step 3): **Hurdle (LightGBM+LightGBM)** (R2=0.440, gate PASS).
Best deep variant **beats** the best classical model by +0.332 R2.

Q3 passes the MSE < Var(Y) gate here too, consistent with step 3's finding that severity *is* predictable once a zero-inflation-aware model (hurdle: P(flow>0) x magnitude) replaces plain squared-error regression on log1p(flow).

## Training detail per variant

- **lstm**: 433,756 train / 76,641 val rows, best val loss -6.8115, vocab size 35.
- **transformer**: 433,756 train / 76,641 val rows, best val loss -6.9447, vocab size 35.

## Notes

- Single grouped-by-License 85/15 train/val split (not k-fold) -- retraining two deep variants k times each wasn't judged worth the added cost over a single split.
- **Training stability, resolved:** an earlier single Tweedie-loss Q3 head caused training to diverge to NaN partway through the epoch budget at full data scale, regardless of gradient clipping, `log_var` clamping, or LR scheduling (all tried and documented in earlier report versions/git history). Restructuring Q3 as a hurdle head (BCE + masked MSE on log1p(flow), both well-conditioned losses) instead of patching around Tweedie's ill-conditioned deviance fixed it at the source: both variants complete the full 15-epoch budget with smooth, monotonically improving loss and zero NaN.
- Saved per variant: `models/{variant}_state_dict.pt` (weights), `models/{variant}_artifacts.joblib` (vocab, scalers, survival bin edges, feature list).