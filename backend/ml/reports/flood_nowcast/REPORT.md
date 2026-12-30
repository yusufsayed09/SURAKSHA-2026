# Task C: Dynamic Flood Nowcast (District-Day) — Honest Evaluation Report

- **Task ID**: `flood_nowcast`
- **Selected Model**: `lightgbm`
- **Validation Scheme**: Expanding-Window Time-Series CV (30-day purge gap, event-grouped) + Held-Out Test >= 2019-01-01

## 1. Cross-Validation Model Comparison (Same Honest Folds)

| Model | Mean CV PR-AUC | Calibrated / Notes |
|---|---|---|
| Climatology (no-skill) | `0.0201` | Constant base rate |
| Existing Rule Baseline | `0.0503` | Fixed thresholds |
| logistic_regression | `0.1314` | monotone=False, smote=False, cal=isotonic |
| random_forest | `0.1216` | monotone=False, smote=False, cal=isotonic |
| extra_trees | `0.1285` | monotone=False, smote=False, cal=isotonic |
| lightgbm | `0.1414` | monotone=True, smote=True, cal=isotonic |
| xgboost | `0.1287` | monotone=True, smote=False, cal=isotonic |
| catboost | `0.1269` | monotone=False, smote=False, cal=isotonic |
| SoftVote(Top3) | `0.1398` | lightgbm,logistic_regression,xgboost |
| Stacking(LogReg) | `0.1391` | OOF meta-learner |

## 2. Final Held-Out Test Set Metrics (Touched Once)
- **Test Sample**: `27820` rows (`740` positives, no-skill PR-AUC = `0.0266`)
- **Decision Threshold (F2 / Critical Recall)**: `0.06` (Critical: `0.0102`)
- **PR-AUC**: `0.0434` [0.0383, 0.0503] (vs Rule Baseline: `0.0634`)
- **ROC-AUC**: `0.6113` [0.5882, 0.6327]
- **Recall (POD)**: `0.2595` [0.2258, 0.2915]
- **Precision**: `0.0640` [0.0554, 0.0731]
- **F1 / F2 / MCC / Balanced Acc**: `0.1026` / `0.1610` / `0.0808` / `0.5779`
- **FAR / CSI**: `0.9360` / `0.0541`
- **Brier Score / Skill (BSS) / ECE**: `0.0263` / `-0.0157` / `0.0088`
- **Confusion Matrix**: `TP=192, FP=2809, TN=24271, FN=548`

## 3. Calibration Summary
- Chosen method: `isotonic` (Brier `0.0436` → `0.0178`, ECE `0.1031` → `0.0`)

## 4. Focus District Breakdown (Held-Out Test)

| District | N Pos / Total | PR-AUC | ROC-AUC | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Kodagu | 57 / 1070 | 0.0817 | 0.6179 | 0.1579 | 0.0900 | 0.0510 |
| Wayanad | 37 / 1070 | 0.0869 | 0.7043 | 0.5946 | 0.0738 | 0.0334 |
| Kolhapur | 72 / 1070 | 0.1938 | 0.6908 | 0.3056 | 0.2178 | 0.0624 |
| Rudraprayag | 41 / 1070 | 0.0763 | 0.7215 | 0.0000 | 0.0000 | 0.0379 |

## 5. SHAP Explainability & Physics Sanity Checks

Top SHAP features:
- `region_group`: mean |SHAP| = `0.62456`
- `rain_d1`: mean |SHAP| = `0.35219`
- `consecutive_wet_days`: mean |SHAP| = `0.2913`
- `et0_7d_sum`: mean |SHAP| = `0.26521`
- `doy_sin`: mean |SHAP| = `0.14828`
- `rain_3d`: mean |SHAP| = `0.14111`
- `dist_river_segments_per_100km2`: mean |SHAP| = `0.12648`
- `rain_ratio_3d_30d`: mean |SHAP| = `0.09118`

Physics checks:
- `rain_3d` (positive (+)): corr=0.821 → `PASS`
- `rain_7d` (positive (+)): corr=0.781 → `PASS`
- `upstream_rain_3d` (positive (+)): corr=0.683 → `PASS`
- `id_threshold_ratio` (positive (+)): corr=0.0 → `PASS`

## Landmark Historical Event Case Studies (Strict Held-Out Test Set)
- **Kolhapur Aug 2019** (`2019-08-05..2019-08-12`): recorded event days=4, peak predicted prob=`0.1484` on `2019-08-05`, window mean=`0.1184`
- **Kolhapur Jul 2021** (`2021-07-21..2021-07-26`): recorded event days=5, peak predicted prob=`0.095` on `2021-07-21`, window mean=`0.079`

## 6. Plots
- `pr_curve.png`, `roc_curve.png`, `calibration.png`, `confusion_matrix.png`, `shap_summary.png`
