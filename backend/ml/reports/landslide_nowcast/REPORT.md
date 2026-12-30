# Task B: Dynamic Landslide Nowcast (District-Day) — Honest Evaluation Report

- **Task ID**: `landslide_nowcast`
- **Selected Model**: `extra_trees`
- **Validation Scheme**: Expanding-Window Time-Series CV (30-day purge gap, event-grouped) + Held-Out Test >= 2018-01-01

## 1. Cross-Validation Model Comparison (Same Honest Folds)

| Model | Mean CV PR-AUC | Calibrated / Notes |
|---|---|---|
| Climatology (no-skill) | `0.0035` | Constant base rate |
| Existing Rule Baseline | `0.0275` | Fixed thresholds |
| Caine ID-Threshold | `0.0184` | Empirical 72h ID curve |
| logistic_regression | `0.0333` | monotone=False, smote=False, cal=isotonic |
| random_forest | `0.0403` | monotone=False, smote=False, cal=isotonic |
| extra_trees | `0.0507` | monotone=False, smote=False, cal=isotonic |
| lightgbm | `0.0321` | monotone=True, smote=True, cal=isotonic |
| xgboost | `0.0454` | monotone=True, smote=False, cal=isotonic |
| catboost | `0.0504` | monotone=False, smote=False, cal=isotonic |
| SoftVote(Top3) | `0.0355` | extra_trees,catboost,xgboost |
| Stacking(LogReg) | `0.0355` | OOF meta-learner |

## 2. Final Held-Out Test Set Metrics (Touched Once)
- **Test Sample**: `38948` rows (`70` positives, no-skill PR-AUC = `0.0018`)
- **Decision Threshold (F2 / Critical Recall)**: `0.0209` (Critical: `0.0059`)
- **PR-AUC**: `0.0034` [0.0024, 0.0046] (vs Rule Baseline: `0.0051`)
- **ROC-AUC**: `0.6919` [0.6399, 0.755]
- **Recall (POD)**: `0.0714` [0.0146, 0.1382]
- **Precision**: `0.0020` [0.0004, 0.004]
- **F1 / F2 / MCC / Balanced Acc**: `0.0038` / `0.0089` / `0.0011` / `0.5032`
- **FAR / CSI**: `0.9980` / `0.0019`
- **Brier Score / Skill (BSS) / ECE**: `0.0019` / `-0.0335` / `0.0029`
- **Confusion Matrix**: `TP=5, FP=2525, TN=36353, FN=65`

## 3. Calibration Summary
- Chosen method: `isotonic` (Brier `0.109` → `0.0036`, ECE `0.2618` → `0.0`)

## 4. Focus District Breakdown (Held-Out Test)

| District | N Pos / Total | PR-AUC | ROC-AUC | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Kodagu | 7 / 1498 | 0.0298 | 0.7408 | 0.0000 | 0.0000 | 0.0046 |
| Wayanad | 7 / 1498 | 0.0105 | 0.5439 | 0.0000 | 0.0000 | 0.0047 |
| Kolhapur | 6 / 1498 | 0.3651 | 0.9887 | 0.0000 | 0.0000 | 0.0040 |
| Rudraprayag | 0 / 1498 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0003 |

## 5. SHAP Explainability & Physics Sanity Checks

Top SHAP features:
- `rain_3d`: mean |SHAP| = `0.05595`
- `region_group`: mean |SHAP| = `0.04371`
- `log1p_rain_3d`: mean |SHAP| = `0.02675`
- `dist_hand_mean_m`: mean |SHAP| = `0.02046`
- `dist_slope_p90_deg`: mean |SHAP| = `0.01951`
- `dist_slope_mean_deg`: mean |SHAP| = `0.01653`
- `dist_relief_mean_m`: mean |SHAP| = `0.01609`
- `dist_elev_mean_m`: mean |SHAP| = `0.01567`

Physics checks:
- `rain_3d` (positive (+)): corr=0.759 → `PASS`
- `rain_7d` (positive (+)): corr=0.748 → `PASS`
- `upstream_rain_3d` (positive (+)): corr=0.862 → `PASS`
- `id_threshold_ratio` (positive (+)): corr=0.892 → `PASS`

## Landmark Historical Event Case Studies (Strict Held-Out Test Set)
- **Kodagu Aug 2018** (`2018-08-01..2018-08-20`): recorded event days=5, peak predicted prob=`0.0059` on `2018-08-15`, window mean=`0.0023`
- **Kolhapur Aug 2019** (`2019-08-05..2019-08-12`): recorded event days=3, peak predicted prob=`0.009` on `2019-08-05`, window mean=`0.0062`
- **Kolhapur Jul 2021** (`2021-07-21..2021-07-26`): recorded event days=3, peak predicted prob=`0.0059` on `2021-07-21`, window mean=`0.0046`
- **Wayanad Jul 2024 (Chooralmala)** (`2024-07-28..2024-08-01`): recorded event days=1, peak predicted prob=`0.0059` on `2024-07-31`, window mean=`0.0035`

## 6. Plots
- `pr_curve.png`, `roc_curve.png`, `calibration.png`, `confusion_matrix.png`, `shap_summary.png`
