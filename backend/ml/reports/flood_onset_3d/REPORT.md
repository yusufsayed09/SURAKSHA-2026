# Task C Variant: 1–3 Day Flood Onset Forecast — Honest Evaluation Report

- **Task ID**: `flood_onset_3d`
- **Selected Model**: `SoftVote(Top3)`
- **Validation Scheme**: Expanding-Window Time-Series CV (30-day purge gap, event-grouped) + Held-Out Test >= 2019-01-01

## 1. Cross-Validation Model Comparison (Same Honest Folds)

| Model | Mean CV PR-AUC | Calibrated / Notes |
|---|---|---|
| Climatology (no-skill) | `0.0137` | Constant base rate |
| Existing Rule Baseline | `0.0187` | Fixed thresholds |
| logistic_regression | `0.0482` | monotone=False, smote=False, cal=isotonic |
| random_forest | `0.0602` | monotone=False, smote=False, cal=isotonic |
| extra_trees | `0.0569` | monotone=False, smote=False, cal=isotonic |
| lightgbm | `0.0630` | monotone=True, smote=True, cal=isotonic |
| xgboost | `0.0606` | monotone=False, smote=False, cal=isotonic |
| catboost | `0.0584` | monotone=False, smote=False, cal=isotonic |
| SoftVote(Top3) | `0.0692` | lightgbm,xgboost,random_forest |
| Stacking(LogReg) | `0.0695` | OOF meta-learner |

## 2. Final Held-Out Test Set Metrics (Touched Once)
- **Test Sample**: `27820` rows (`596` positives, no-skill PR-AUC = `0.0214`)
- **Decision Threshold (F2 / Critical Recall)**: `0.0327` (Critical: `0.0085`)
- **PR-AUC**: `0.0658` [0.0558, 0.0814] (vs Rule Baseline: `0.0410`)
- **ROC-AUC**: `0.7102` [0.6861, 0.7333]
- **Recall (POD)**: `0.3104` [0.276, 0.3495]
- **Precision**: `0.0749` [0.0647, 0.0862]
- **F1 / F2 / MCC / Balanced Acc**: `0.1206` / `0.1905` / `0.1152` / `0.6132`
- **FAR / CSI**: `0.9251` / `0.0642`
- **Brier Score / Skill (BSS) / ECE**: `0.0207` / `0.0146` / `0.0081`
- **Confusion Matrix**: `TP=185, FP=2286, TN=24938, FN=411`

## 3. Calibration Summary
- Chosen method: `isotonic` (Brier `0.0374` → `0.0118`, ECE `0.1259` → `0.0`)

## 4. Focus District Breakdown (Held-Out Test)

| District | N Pos / Total | PR-AUC | ROC-AUC | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Kodagu | 21 / 1070 | 0.0359 | 0.6704 | 0.1429 | 0.0429 | 0.0192 |
| Wayanad | 78 / 1070 | 0.1748 | 0.6701 | 0.6410 | 0.1214 | 0.0673 |
| Kolhapur | 32 / 1070 | 0.0747 | 0.6447 | 0.1250 | 0.1481 | 0.0291 |
| Rudraprayag | 25 / 1070 | 0.0632 | 0.7906 | 0.0000 | 0.0000 | 0.0231 |

## 5. SHAP Explainability & Physics Sanity Checks

Top SHAP features:
- `consecutive_wet_days`: mean |SHAP| = `0.45493`
- `region_group`: mean |SHAP| = `0.19677`
- `rain_d1`: mean |SHAP| = `0.18446`
- `dist_river_segments_per_100km2`: mean |SHAP| = `0.11126`
- `et0_7d_sum`: mean |SHAP| = `0.10398`
- `rain_3d`: mean |SHAP| = `0.09243`
- `doy_sin`: mean |SHAP| = `0.03974`
- `dist_low_lying_hand_lt5m_pct`: mean |SHAP| = `0.03555`

Physics checks:
- `rain_3d` (positive (+)): corr=0.619 → `PASS`
- `rain_7d` (positive (+)): corr=0.75 → `PASS`
- `upstream_rain_3d` (positive (+)): corr=0.487 → `PASS`
- `id_threshold_ratio` (positive (+)): corr=0.548 → `PASS`

## Landmark Historical Event Case Studies (Strict Held-Out Test Set)
- **Kolhapur Aug 2019** (`2019-08-05..2019-08-12`): recorded event days=0, peak predicted prob=`0.0376` on `2019-08-08`, window mean=`0.0266`
- **Kolhapur Jul 2021** (`2021-07-21..2021-07-26`): recorded event days=2, peak predicted prob=`0.0376` on `2021-07-24`, window mean=`0.0294`

## 6. Plots
- `pr_curve.png`, `roc_curve.png`, `calibration.png`, `confusion_matrix.png`, `shap_summary.png`
