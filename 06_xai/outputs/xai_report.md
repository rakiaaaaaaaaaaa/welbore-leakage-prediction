# Step 6 -- Explainable AI Report

Interprets the best classical model per task (from step 3/5), using native + permutation feature importance, SHAP (global summary + local waterfalls), LIME (local), and Partial Dependence Plots (global). Deep model excluded from this stage -- see `model_utils.py`.

## Q1 -- Leakage classification

Model: **LGBMClassifier**, 510,397 rows.

### Global: feature importance

Top 10 by permutation importance (held-out grouped split):

                         feature  importance_mean  importance_std
                        age_days         0.753383        0.002181
            shut_in_pressure_kpa         0.127376        0.003305
                     spud_decade         0.066545        0.001691
     Surface_Hole_UTM_Northing_m         0.050409        0.000635
                op_depth_range_m         0.046184        0.001017
                op_timespan_days         0.043002        0.001098
         production_shoe_depth_m         0.041046        0.001074
production_cem_thickness_calc_mm         0.034423        0.000594
      Surface_Hole_UTM_Easting_m         0.033071        0.000809
            surface_shoe_depth_m         0.030170        0.000778

![importance](figures/q1_importance.png)


### Global: SHAP summary

                          feature  mean_abs_shap
                         age_days       2.893400
                      spud_decade       1.019969
             shut_in_pressure_kpa       0.891643
   surface_cement_amount_m3_equiv       0.434315
 production_cem_thickness_calc_mm       0.381126
    surface_cem_thickness_calc_mm       0.357798
    shut_in_pressure_kpa__missing       0.351003
      Surface_Hole_UTM_Northing_m       0.336687
             surface_shoe_depth_m       0.243798
production_cement_amount_m3_equiv       0.221522

![shap summary](figures/q1_shap_summary.png)


### Global: Partial Dependence

Top 6 features by permutation importance: ['age_days', 'shut_in_pressure_kpa', 'spud_decade', 'Surface_Hole_UTM_Northing_m', 'op_depth_range_m', 'op_timespan_days']

![pdp](figures/q1_pdp.png)


### Local: individual prediction explanations

- highest_confidence_leak: score=1.000, true_value=1.000, row_index=82521
- No false_negative example found for q1.

![local explanation](figures/q1_shap_waterfall_highest_confidence_leak.png)

![local explanation](figures/q1_lime_highest_confidence_leak.png)

## Q2 -- Time-to-leak regression

Model: **LGBMRegressor**, 36,735 rows.

### Global: feature importance

Top 10 by permutation importance (held-out grouped split):

                       feature  importance_mean  importance_std
                   spud_decade         0.720442        0.005745
              op_timespan_days         0.333602        0.003909
          shut_in_pressure_kpa         0.025081        0.000899
   Surface_Hole_UTM_Northing_m         0.021473        0.000407
    Surface_Hole_UTM_Easting_m         0.018196        0.000396
surface_cement_amount_m3_equiv         0.017552        0.000515
              op_depth_range_m         0.016045        0.000746
       production_shoe_depth_m         0.015391        0.000561
          surface_shoe_depth_m         0.014726        0.000414
              total_perf_shots         0.008398        0.000262

![importance](figures/q2_importance.png)


### Global: SHAP summary

                       feature  mean_abs_shap
                   spud_decade    2310.761723
              op_timespan_days    1373.896641
surface_cement_amount_m3_equiv     457.472773
          shut_in_pressure_kpa     245.253704
 surface_cement_types__missing     166.467428
   Surface_Hole_UTM_Northing_m     135.994854
              op_depth_range_m     132.885309
    Surface_Hole_UTM_Easting_m     129.886449
       production_shoe_depth_m     116.974690
                     n_op_frac     105.339008

![shap summary](figures/q2_shap_summary.png)


### Global: Partial Dependence

Top 6 features by permutation importance: ['spud_decade', 'op_timespan_days', 'shut_in_pressure_kpa', 'Surface_Hole_UTM_Northing_m', 'Surface_Hole_UTM_Easting_m', 'surface_cement_amount_m3_equiv']

![pdp](figures/q2_pdp.png)


### Local: individual prediction explanations

- highest_predicted: score=37916.930, true_value=42116.000, row_index=900
- median_prediction: score=4182.098, true_value=3201.000, row_index=14204

![local explanation](figures/q2_shap_waterfall_highest_predicted.png)

![local explanation](figures/q2_lime_highest_predicted.png)

![local explanation](figures/q2_shap_waterfall_median_prediction.png)

![local explanation](figures/q2_lime_median_prediction.png)

## Q3 -- Severity regression

Model: **DecisionTreeRegressor**, 36,735 rows.

### Global: feature importance

Top 10 by permutation importance (held-out grouped split):

                                       feature  importance_mean  importance_std
                          shut_in_pressure_kpa         1.991101        0.019937
                                      age_days         0.067424        0.002173
                   Surface_Hole_UTM_Northing_m         0.005928        0.000530
                       production_shoe_depth_m         0.005073        0.000176
         surface_dominant_cement_type__missing         0.003180        0.000178
    production_cement_amount_m3_equiv__missing         0.002923        0.000150
                                   spud_decade         0.002216        0.000777
                              op_timespan_days         0.002067        0.000070
                 surface_cement_types__missing         0.001887        0.000384
production_dominant_cement_type_g + 37 pc salt         0.001526        0.000000

![importance](figures/q3_importance.png)


### Global: SHAP summary

                                   feature  mean_abs_shap
                      shut_in_pressure_kpa       1.123098
                                  age_days       0.146126
               Surface_Hole_UTM_Northing_m       0.021420
                   production_shoe_depth_m       0.018349
                          op_timespan_days       0.015476
production_cement_amount_m3_equiv__missing       0.007595
                          n_op_plug_packer       0.006158
     surface_dominant_cement_type__missing       0.005775
             surface_cement_types__missing       0.005327
                                 n_op_frac       0.004532

![shap summary](figures/q3_shap_summary.png)


### Global: Partial Dependence

Top 6 features by permutation importance: ['shut_in_pressure_kpa', 'age_days', 'Surface_Hole_UTM_Northing_m', 'production_shoe_depth_m', 'surface_dominant_cement_type__missing', 'production_cement_amount_m3_equiv__missing']

![pdp](figures/q3_pdp.png)


### Local: individual prediction explanations

- highest_predicted: score=11.089, true_value=65463.672, row_index=1458
- median_prediction: score=0.608, true_value=0.638, row_index=4431

![local explanation](figures/q3_shap_waterfall_highest_predicted.png)

![local explanation](figures/q3_lime_highest_predicted.png)

![local explanation](figures/q3_shap_waterfall_median_prediction.png)

![local explanation](figures/q3_lime_median_prediction.png)
