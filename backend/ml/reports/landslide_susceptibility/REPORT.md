# Task A: Static Landslide Susceptibility — Honest Evaluation Report

- **Task ID**: `landslide_susceptibility`
- **Selected Model**: `SoftVote(Top3)`
- **Validation Scheme**: 10 km Spatial Block Cross-Validation + Leave-One-District-Out (Focus Districts)

## 1. Cross-Validation Model Comparison (Same Honest Folds)

| Model | Mean CV PR-AUC | Calibrated / Notes |
|---|---|---|
| Climatology (no-skill) | `0.1665` | Constant base rate |
| Existing Rule Baseline | `0.2627` | Slope+River+Rain rule |
| logistic_regression | `0.5208` | monotone=False, smote=False, cal=isotonic |
| random_forest | `0.6621` | monotone=False, smote=False, cal=isotonic |
| extra_trees | `0.6423` | monotone=False, smote=False, cal=isotonic |
| lightgbm | `0.6556` | monotone=True, smote=True, cal=isotonic |
| xgboost | `0.6649` | monotone=False, smote=False, cal=isotonic |
| catboost | `0.6653` | monotone=False, smote=False, cal=isotonic |
| SoftVote(Top3) | `0.6785` | catboost,xgboost,random_forest |
| Stacking(LogReg) | `0.6787` | OOF meta-learner |

## 2. Final Held-Out Test Set Metrics (Touched Once)
- **Test Sample**: `418` rows (`70` positives, no-skill PR-AUC = `0.1675`)
- **Decision Threshold (F2 / Critical Recall)**: `0.14` (Critical: `0.0838`)
- **PR-AUC**: `0.6150` [0.5042, 0.7139] (vs Rule Baseline: `0.2073`)
- **ROC-AUC**: `0.8461` [0.7924, 0.8941]
- **Recall (POD)**: `0.7286` [0.6227, 0.8333]
- **Precision**: `0.3984` [0.3122, 0.4808]
- **F1 / F2 / MCC / Balanced Acc**: `0.5152` / `0.6250` / `0.4110` / `0.7537`
- **FAR / CSI**: `0.6016` / `0.3469`
- **Brier Score / Skill (BSS) / ECE**: `0.1002` / `0.2812` / `0.0396`
- **Confusion Matrix**: `TP=51, FP=77, TN=271, FN=19`

## 3. Calibration Summary
- Chosen method: `isotonic` (Brier `0.1336` → `0.0864`, ECE `0.1924` → `0.0`)

## 4. Focus District Breakdown (Held-Out Test)

| District | N Pos / Total | PR-AUC | ROC-AUC | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Kodagu | 4 / 11 | 0.8875 | 0.9464 | 1.0000 | 0.5000 | 0.1169 |
| Wayanad | 0 / 6 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0561 |
| Kolhapur | 0 / 4 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0085 |
| Rudraprayag | 1 / 14 | 0.3333 | 0.8462 | 0.0000 | 0.0000 | 0.0763 |

## 5. SHAP Explainability & Physics Sanity Checks

Top SHAP features:
- `dist_to_road_km`: mean |SHAP| = `0.62802`
- `lc_builtup_frac_5x5`: mean |SHAP| = `0.34276`
- `dist_to_river_km`: mean |SHAP| = `0.16207`
- `road_density_5km_pts`: mean |SHAP| = `0.12423`
- `elevation_m`: mean |SHAP| = `0.10443`
- `region_group`: mean |SHAP| = `0.05941`
- `lc_cropland_frac_5x5`: mean |SHAP| = `0.05701`
- `tpi`: mean |SHAP| = `0.04386`

Physics checks:
- `slope_deg` (positive (+)): corr=0.832 → `PASS`
- `relative_relief` (positive (+)): corr=0.464 → `PASS`
- `clim_p95_daily_rain_mm` (positive (+)): corr=0.5 → `PASS`

## Extra Task A Spatial Generalization Checks
- **Spatial Capture Metrics (Held-out Blocks)**: Top 10% area captures `40.0%` of landslides; Top 20% captures `64.29%` (Capture Curve AUC = `0.7874`).
- **Forbidden Random K-Fold Reference (Overestimated due to spatial autocorrelation!)**: `0.6667` vs Honest Spatial Block CV `0.6653`.
- **Neg:Pos Ratio Ablation (Spatial Block CV PR-AUC)**: `{"1:1": 0.8583, "1:5": 0.6587, "1:10": 0.5495}`.

### Leave-One-District-Out (Zero-Shot Unseen Focus District)

| Held-out Focus District | N Pos / Total | LODO PR-AUC | LODO ROC-AUC | LODO Brier |
|---|---|---|---|---|
| Kodagu | 7 / 42 | 0.5406 | 0.7633 | 0.2103 |
| Wayanad | 12 / 72 | 0.3571 | 0.6389 | 0.2569 |
| Kolhapur | 6 / 36 | 0.7708 | 0.9056 | 0.1354 |
| Rudraprayag | 16 / 96 | 0.7662 | 0.9352 | 0.1408 |
- GeoTIFF & GeoJSON exported: `62931` map points.

## 6. Plots
- `pr_curve.png`, `roc_curve.png`, `calibration.png`, `confusion_matrix.png`, `shap_summary.png`
