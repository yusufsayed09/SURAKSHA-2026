# SURAKSHA ML Feature Leakage Audit

Every predictor across Tasks A, B, and C has been audited for temporal causality, spatial independence, and post-event leakage.

## 1. Strict Exclusions (Never Model Inputs)
- `latitude`, `longitude`, `district_id`, `district`, `spatial_block_id`: excluded from Task A feature matrix so the model cannot memorize GPS hotspots or cheat Spatial Block / Leave-One-District-Out CV.
- `sources_agreed`, `source_agreement_count`, `event_date`: post-hoc catalog provenance attributes.
- `severity_raw`, `area_affected_sqkm`, `human_fatality`, `human_displaced`: known ONLY after a flood finishes — strictly barred from Task C nowcast.
- Same-day weather (`precip_mm` on `date == t`) & future weather (`t+1..`): NEVER included in dynamic Task B/C rows.

## 2. Feature Provenance & Safety Proof

| Feature Group | Variables | Available Before Prediction? | Leak Prevention Mechanism |
|---|---|---|---|
| Terrain (Dem-90m) | `elevation_m`, `slope_deg`, `aspect_*`, `plan/profile_curvature`, `tpi`, `tri`, `roughness`, `relative_relief`, `twi`, `flow_acc_log`, `hand_m`, `3x3/5x5` means | Static physical surface (Copernicus DEM) | Pre-existing topography independent of hazard dates |
| Hydrology & Roads | `dist_to_river_km`, `dist_to_road_km`, `river_density_5km_pts`, `road_density_5km_pts`, `nearest_stream_order` | Static OSM infrastructure | Spatial network geometry; no target labels encoded |
| Land Cover & Soil | `lc_*`, `soil_clay/sand/silt/bulk_density` | Static satellite/soil baseline | ESA WorldCover 2021 + ISRIC SoilGrids 250 m |
| Climatology | `clim_mean_annual_rain_mm`, `clim_mean_jjas_rain_mm`, `clim_p95_daily_rain_mm` | Static pre-test normals (`<= 2018`) | Computed strictly on pre-test training years |
| Dynamic Rainfall | `rain_d1`, `rain_3d`, `rain_7d`, `rain_15d`, `rain_30d`, `log1p_*`, `max_*`, `consecutive_wet_days`, `moisture_surplus_15d`, `upstream_rain_*`, `id_threshold_ratio` | Strictly `<= t - 1` | Computed via `.shift(1)` prior to rolling windows; verified by `test_no_future_leakage_in_rolling_rainfall` |
| Rain Anomaly Percentile | `rain_3d_percentile_train` | Strictly training fold years | Quantile rank fit on each CV training fold only via `compute_rain_anomaly_percentile` |
| District Susceptibility (Task B) | `susc_oof_mean`, `susc_oof_p90`, `susc_oof_max` | Strictly without target district's labels | Produced via Out-Of-Fold predictions from Task A |
| Temporal/Spatial CV | 10 km Spatial Block + LODO (Task A); Expanding Time-Series + 30d Purge + Event Grouping (Tasks B & C) | Held-out test untouched until freeze | Every imputer, scaler, collinearity pruner, SMOTE, and calibrator fit strictly inside training folds |
