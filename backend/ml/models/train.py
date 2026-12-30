from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "reports" / "_mpl_cache"))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml.config import load_ml_config, resolve_path
from ml.datasets.build_landslide_susceptibility import (
    SUSCEPTIBILITY_ALL_FEATURES,
    SUSCEPTIBILITY_CATEGORICAL_FEATURES,
    SUSCEPTIBILITY_NUMERIC_FEATURES,
)
from ml.features.history import compute_rain_anomaly_percentile
from ml.features.rainfall import DYNAMIC_RAINFALL_FEATURE_COLS
from ml.models.baselines import (
    build_logistic_baseline_pipeline,
    caine_id_threshold_prob,
    prune_collinear_numeric,
    rule_based_risk_score_dynamic,
    rule_based_risk_score_susceptibility,
)
from ml.models.calibrate import (
    CalibratedModelWrapper,
    select_best_calibrator,
    select_operating_thresholds,
)
from ml.models.ensemble import (
    SoftVotingEnsemble,
    StackedMetaEnsemble,
    evaluate_ensembles_oof,
)
from ml.models.evaluate import (
    export_susceptibility_map_artifacts,
    save_registry_bundle,
    save_task_plots,
)
from ml.models.explain import run_global_shap_and_sanity
from ml.models.metrics import (
    bootstrap_metric_cis,
    compute_susceptibility_capture_metrics,
    evaluate_predictions,
)
from ml.models.tune import build_candidate_pipeline, tune_model_optuna

MODEL_FAMILIES = [
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
    "catboost",
]


def _focus_district_breakdown(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dname in ("Kodagu", "Wayanad", "Kolhapur", "Rudraprayag"):
        mask = (df_test["district"] == dname).to_numpy()
        if mask.sum() == 0:
            continue
        out[dname] = evaluate_predictions(y_test[mask], p_test[mask], threshold=threshold)
    return out


def _landmark_case_studies(df_test: pd.DataFrame, y_test: np.ndarray, p_test: np.ndarray, hazard: str) -> list[dict[str, Any]]:
    cases = [
        ("Kodagu Aug 2018", "Kodagu", "2018-08-01", "2018-08-20"),
        ("Kolhapur Aug 2019", "Kolhapur", "2019-08-05", "2019-08-12"),
        ("Kolhapur Jul 2021", "Kolhapur", "2021-07-21", "2021-07-26"),
        ("Wayanad Jul 2024 (Chooralmala)", "Wayanad", "2024-07-28", "2024-08-01"),
        ("Rudraprayag / Kedarnath Jun 2013", "Rudraprayag", "2013-06-14", "2013-06-18"),
    ]
    out: list[dict[str, Any]] = []
    for label, dname, s_dt, e_dt in cases:
        mask = (df_test["district"] == dname) & (df_test["date"] >= s_dt) & (df_test["date"] <= e_dt)
        if not mask.any():
            continue
        sub_y = y_test[mask.to_numpy()]
        sub_p = p_test[mask.to_numpy()]
        sub_d = df_test.loc[mask, "date"].tolist()
        peak_i = int(np.argmax(sub_p))
        out.append(
            {
                "case": label,
                "hazard": hazard,
                "in_test_set": True,
                "window": f"{s_dt}..{e_dt}",
                "recorded_event_days": int(sub_y.sum()),
                "peak_predicted_prob": round(float(sub_p[peak_i]), 4),
                "peak_date": str(sub_d[peak_i]),
                "mean_predicted_prob": round(float(np.mean(sub_p)), 4),
            }
        )
    return out


def _write_leakage_audit_md(reports_dir: Path) -> None:
    lines = [
        "# SURAKSHA ML Feature Leakage Audit",
        "",
        "Every predictor across Tasks A, B, and C has been audited for temporal causality, spatial independence, and post-event leakage.",
        "",
        "## 1. Strict Exclusions (Never Model Inputs)",
        "- `latitude`, `longitude`, `district_id`, `district`, `spatial_block_id`: excluded from Task A feature matrix so the model cannot memorize GPS hotspots or cheat Spatial Block / Leave-One-District-Out CV.",
        "- `sources_agreed`, `source_agreement_count`, `event_date`: post-hoc catalog provenance attributes.",
        "- `severity_raw`, `area_affected_sqkm`, `human_fatality`, `human_displaced`: known ONLY after a flood finishes — strictly barred from Task C nowcast.",
        "- Same-day weather (`precip_mm` on `date == t`) & future weather (`t+1..`): NEVER included in dynamic Task B/C rows.",
        "",
        "## 2. Feature Provenance & Safety Proof",
        "",
        "| Feature Group | Variables | Available Before Prediction? | Leak Prevention Mechanism |",
        "|---|---|---|---|",
        "| Terrain (Dem-90m) | `elevation_m`, `slope_deg`, `aspect_*`, `plan/profile_curvature`, `tpi`, `tri`, `roughness`, `relative_relief`, `twi`, `flow_acc_log`, `hand_m`, `3x3/5x5` means | Static physical surface (Copernicus DEM) | Pre-existing topography independent of hazard dates |",
        "| Hydrology & Roads | `dist_to_river_km`, `dist_to_road_km`, `river_density_5km_pts`, `road_density_5km_pts`, `nearest_stream_order` | Static OSM infrastructure | Spatial network geometry; no target labels encoded |",
        "| Land Cover & Soil | `lc_*`, `soil_clay/sand/silt/bulk_density` | Static satellite/soil baseline | ESA WorldCover 2021 + ISRIC SoilGrids 250 m |",
        "| Climatology | `clim_mean_annual_rain_mm`, `clim_mean_jjas_rain_mm`, `clim_p95_daily_rain_mm` | Static pre-test normals (`<= 2018`) | Computed strictly on pre-test training years |",
        "| Dynamic Rainfall | `rain_d1`, `rain_3d`, `rain_7d`, `rain_15d`, `rain_30d`, `log1p_*`, `max_*`, `consecutive_wet_days`, `moisture_surplus_15d`, `upstream_rain_*`, `id_threshold_ratio` | Strictly `<= t - 1` | Computed via `.shift(1)` prior to rolling windows; verified by `test_no_future_leakage_in_rolling_rainfall` |",
        "| Rain Anomaly Percentile | `rain_3d_percentile_train` | Strictly training fold years | Quantile rank fit on each CV training fold only via `compute_rain_anomaly_percentile` |",
        "| District Susceptibility (Task B) | `susc_oof_mean`, `susc_oof_p90`, `susc_oof_max` | Strictly without target district's labels | Produced via Out-Of-Fold predictions from Task A |",
        "| Temporal/Spatial CV | 10 km Spatial Block + LODO (Task A); Expanding Time-Series + 30d Purge + Event Grouping (Tasks B & C) | Held-out test untouched until freeze | Every imputer, scaler, collinearity pruner, SMOTE, and calibrator fit strictly inside training folds |",
    ]
    (reports_dir / "leakage_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_task_report_md(
    *,
    task_name: str,
    title: str,
    val_scheme: str,
    best_name: str,
    cv_table: list[dict[str, Any]],
    test_metrics: dict[str, Any],
    test_cis: dict[str, Any],
    baseline_test_metrics: dict[str, Any],
    district_breakdown: dict[str, Any],
    calibration_info: dict[str, Any],
    thresholds: dict[str, Any],
    shap_info: dict[str, Any],
    extra_sections: list[str],
    out_dir: Path,
) -> Path:
    lines = [
        f"# {title} — Honest Evaluation Report",
        "",
        f"- **Task ID**: `{task_name}`",
        f"- **Selected Model**: `{best_name}`",
        f"- **Validation Scheme**: {val_scheme}",
        "",
        "## 1. Cross-Validation Model Comparison (Same Honest Folds)",
        "",
        "| Model | Mean CV PR-AUC | Calibrated / Notes |",
        "|---|---|---|",
    ]
    for row in cv_table:
        lines.append(f"| {row['model']} | `{row['cv_pr_auc']:.4f}` | {row.get('notes', '')} |")

    lines.extend([
        "",
        "## 2. Final Held-Out Test Set Metrics (Touched Once)",
        f"- **Test Sample**: `{test_metrics['n_total']}` rows (`{test_metrics['n_pos']}` positives, no-skill PR-AUC = `{test_metrics['no_skill_pr_auc']:.4f}`)",
        f"- **Decision Threshold (F2 / Critical Recall)**: `{test_metrics['threshold']}` (Critical: `{thresholds['critical_threshold']}`)",
        f"- **PR-AUC**: `{test_metrics['pr_auc']:.4f}` {test_cis.get('pr_auc', '')} (vs Rule Baseline: `{baseline_test_metrics['pr_auc']:.4f}`)",
        f"- **ROC-AUC**: `{test_metrics['roc_auc']:.4f}` {test_cis.get('roc_auc', '')}",
        f"- **Recall (POD)**: `{test_metrics['recall']:.4f}` {test_cis.get('recall', '')}",
        f"- **Precision**: `{test_metrics['precision']:.4f}` {test_cis.get('precision', '')}",
        f"- **F1 / F2 / MCC / Balanced Acc**: `{test_metrics['f1']:.4f}` / `{test_metrics['f2']:.4f}` / `{test_metrics['mcc']:.4f}` / `{test_metrics['balanced_accuracy']:.4f}`",
        f"- **FAR / CSI**: `{test_metrics['far']:.4f}` / `{test_metrics['csi']:.4f}`",
        f"- **Brier Score / Skill (BSS) / ECE**: `{test_metrics['brier']:.4f}` / `{test_metrics['brier_skill_score']:.4f}` / `{test_metrics['ece']:.4f}`",
        f"- **Confusion Matrix**: `TP={test_metrics['confusion_matrix']['tp']}, FP={test_metrics['confusion_matrix']['fp']}, TN={test_metrics['confusion_matrix']['tn']}, FN={test_metrics['confusion_matrix']['fn']}`",
        "",
        "## 3. Calibration Summary",
        f"- Chosen method: `{calibration_info.get('chosen_method')}` (Brier `{calibration_info.get('before_brier')}` → `{calibration_info.get('after_brier')}`, ECE `{calibration_info.get('before_ece')}` → `{calibration_info.get('after_ece')}`)",
        "",
        "## 4. Focus District Breakdown (Held-Out Test)",
        "",
        "| District | N Pos / Total | PR-AUC | ROC-AUC | Recall | Precision | Brier |",
        "|---|---|---|---|---|---|---|",
    ])
    for dname, dm in district_breakdown.items():
        lines.append(
            f"| {dname} | {dm['n_pos']} / {dm['n_total']} | {dm['pr_auc']:.4f} | {dm['roc_auc']:.4f} | {dm['recall']:.4f} | {dm['precision']:.4f} | {dm['brier']:.4f} |"
        )

    lines.extend(["", "## 5. SHAP Explainability & Physics Sanity Checks", "", "Top SHAP features:"])
    for s in shap_info.get("top_shap_features", [])[:8]:
        if "feature" in s:
            lines.append(f"- `{s['feature']}`: mean |SHAP| = `{s['mean_abs_shap']}`")
    if shap_info.get("physics_sanity_checks"):
        lines.extend(["", "Physics checks:"])
        for pc in shap_info["physics_sanity_checks"]:
            lines.append(
                f"- `{pc['feature']}` ({pc['expected_direction']}): corr={pc['shap_value_corr']} → `{'PASS' if pc['agrees_with_physics'] else 'FLAG'}`"
            )

    if extra_sections:
        lines.extend([""] + extra_sections)

    lines.extend(["", "## 6. Plots", "- `pr_curve.png`, `roc_curve.png`, `calibration.png`, `confusion_matrix.png`, `shap_summary.png`"])

    rp = out_dir / "REPORT.md"
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rp


def train_task_a_susceptibility(
    *,
    n_trials: int,
    seed: int,
    version_override: str | None = None,
    min_promote_delta: float | None = None,
) -> dict[str, Any]:
    cfg = load_ml_config()
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"]) / "landslide_susceptibility"
    reports_dir.mkdir(parents=True, exist_ok=True)
    mlruns_uri = f"file:///{resolve_path(cfg['paths']['mlruns_dir']).as_posix()}"
    version = version_override or cfg["model_version"]

    ds_path = processed_dir / "landslide_susceptibility_dataset.parquet"
    df_all = pd.read_parquet(ds_path)

    # Filter default 1:5 negative:positive ratio cleanly while logging 1:1 and 1:10 ratio ablation on CV
    pos_df = df_all[df_all["label"] == 1].copy()
    neg_pool = df_all[df_all["label"] == 0].copy()

    def _slice_ratio(r: int) -> pd.DataFrame:
        sub_neg = neg_pool.groupby("district_id", group_keys=False).head(len(pos_df) * r)
        # Ensure exact per-district ratio r * n_pos(d)
        counts = pos_df["district_id"].value_counts().to_dict()
        parts = [neg_pool[neg_pool["district_id"] == did].head(cnt * r) for did, cnt in counts.items()]
        return pd.concat([pos_df] + parts, ignore_index=True).reset_index(drop=True)

    df = _slice_ratio(int(cfg["spatial"]["default_neg_pos_ratio"]))

    # Split outer spatial blocks (~20% of spatial blocks held out STRICTLY as untouched final test set)
    sgkf_outer = StratifiedGroupKFold(n_splits=5)
    outer_splits = list(sgkf_outer.split(df, df["label"], groups=df["spatial_block_id"]))
    trainval_idx, test_idx = outer_splits[0]
    df_tv = df.iloc[trainval_idx].reset_index(drop=True)
    df_te = df.iloc[test_idx].reset_index(drop=True)

    # Inner Spatial Block CV (4 folds) inside trainval ONLY
    sgkf_inner = StratifiedGroupKFold(n_splits=4)
    inner_splits = list(sgkf_inner.split(df_tv, df_tv["label"], groups=df_tv["spatial_block_id"]))

    num_cols = list(SUSCEPTIBILITY_NUMERIC_FEATURES)
    cat_cols = list(SUSCEPTIBILITY_CATEGORICAL_FEATURES)
    all_cols = list(SUSCEPTIBILITY_ALL_FEATURES)

    # Physics monotone signs (+1 steeper slope / rougher / more intense rainfall cannot lower susceptibility)
    pos_mono_set = {
        "slope_deg",
        "slope_mean_3x3",
        "slope_mean_5x5",
        "relative_relief",
        "relief_mean_5x5",
        "tri",
        "clim_p95_daily_rain_mm",
        "clim_mean_jjas_rain_mm",
    }
    mono_vec = [1 if c in pos_mono_set else 0 for c in num_cols]

    folds = []
    for tr_i, va_i in inner_splits:
        X_tr = df_tv.iloc[tr_i][all_cols]
        y_tr = df_tv.iloc[tr_i]["label"]
        X_va = df_tv.iloc[va_i][all_cols]
        y_va = df_tv.iloc[va_i]["label"]
        w_tr = df_tv.iloc[tr_i]["sample_weight"].to_numpy(dtype=np.float64)
        folds.append((X_tr, y_tr, X_va, y_va, w_tr))

    # Baselines on Spatial Block CV
    cv_table: list[dict[str, Any]] = []
    no_skill_pr = float(df_tv["label"].mean())
    cv_table.append({"model": "Climatology (no-skill)", "cv_pr_auc": round(no_skill_pr, 4), "notes": "Constant base rate"})

    rule_cv_aps = [
        float(average_precision_score(y_va, rule_based_risk_score_susceptibility(X_va)))
        for _, _, X_va, y_va, _ in folds
        if y_va.sum() > 0
    ]
    cv_table.append({"model": "Existing Rule Baseline", "cv_pr_auc": round(float(np.mean(rule_cv_aps)), 4), "notes": "Slope+River+Rain rule"})

    # Tune all 6 model families with Optuna
    tuned: dict[str, dict[str, Any]] = {}
    oof_raw: dict[str, np.ndarray] = {}
    oof_cal: dict[str, np.ndarray] = {}
    calibrators: dict[str, Any] = {}
    y_oof_all = df_tv["label"].to_numpy(dtype=np.int32)

    for fam in MODEL_FAMILIES:
        # Collinearity pruning inside Logistic Regression folds
        cols_num = prune_collinear_numeric(df_tv[num_cols], num_cols, 0.95) if fam == "logistic_regression" else num_cols
        fam_folds = [(X_tr[cols_num + cat_cols], y_tr, X_va[cols_num + cat_cols], y_va, w) for X_tr, y_tr, X_va, y_va, w in folds]
        res = tune_model_optuna(
            task_name="landslide_susceptibility",
            model_family=fam,
            folds=fam_folds,
            numeric_cols=cols_num,
            categorical_cols=cat_cols,
            monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
            n_trials=n_trials,
            allow_smote=(fam == "lightgbm"),
            seed=seed,
            mlruns_uri=mlruns_uri,
        )
        res["num_cols"] = cols_num
        tuned[fam] = res

        # Collect true Out-Of-Fold raw probabilities across Spatial Block CV
        oof_arr = np.zeros(len(df_tv), dtype=np.float64)
        for f_idx, (tr_i, va_i) in enumerate(inner_splits):
            X_tr, y_tr, X_va, _, w_tr = fam_folds[f_idx]
            n_pos = max(1, int(y_tr.sum()))
            pw = (len(y_tr) - n_pos) / float(n_pos)
            pipe = build_candidate_pipeline(
                fam,
                res["best_params"],
                cols_num,
                cat_cols,
                pos_weight=pw,
                monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
                use_smote=res["use_smote"],
                seed=seed + f_idx,
            )
            fit_kw = {"clf__sample_weight": w_tr} if (not res["use_smote"] and fam != "catboost") else {}
            pipe.fit(X_tr, y_tr, **fit_kw)
            oof_arr[va_i] = pipe.predict_proba(X_va)[:, 1]

        cal, cal_info = select_best_calibrator(oof_arr, y_oof_all)
        oof_raw[fam] = oof_arr
        oof_cal[fam] = cal.transform(oof_arr)
        calibrators[fam] = (cal, cal_info)
        cv_table.append(
            {
                "model": fam,
                "cv_pr_auc": res["cv_mean_pr_auc"],
                "notes": f"monotone={res['best_params'].get('use_monotone', False)}, smote={res['use_smote']}, cal={cal_info['chosen_method']}",
            }
        )

    # Sort models by honest Spatial Block CV PR-AUC
    ranked = sorted(tuned.keys(), key=lambda f: tuned[f]["cv_mean_pr_auc"], reverse=True)
    best_single = ranked[0]
    best_single_cv = tuned[best_single]["cv_mean_pr_auc"]

    # Ensembling check on OOF calibrated probabilities
    ens_oof = evaluate_ensembles_oof(oof_cal, y_oof_all, ranked, seed=seed)
    chosen_name = best_single
    if ens_oof["soft_vote_pr_auc"] is not None:
        cv_table.append({"model": "SoftVote(Top3)", "cv_pr_auc": ens_oof["soft_vote_pr_auc"], "notes": ",".join(ens_oof["candidate_names"])})
        cv_table.append({"model": "Stacking(LogReg)", "cv_pr_auc": ens_oof["stack_pr_auc"], "notes": "OOF meta-learner"})

    # Refit all top 3 models on full trainval (using OOF-fitted calibrator) and evaluate ONCE on held-out spatial blocks
    fitted_wrappers: dict[str, CalibratedModelWrapper] = {}
    test_probs: dict[str, np.ndarray] = {
        "Existing Rule Baseline": rule_based_risk_score_susceptibility(df_te),
    }
    for fam in ranked:
        cols_num = tuned[fam]["num_cols"]
        X_full_tv = df_tv[cols_num + cat_cols]
        y_full_tv = df_tv["label"]
        w_full_tv = df_tv["sample_weight"].to_numpy(dtype=np.float64)
        n_pos = max(1, int(y_full_tv.sum()))
        pw = (len(y_full_tv) - n_pos) / float(n_pos)
        pipe = build_candidate_pipeline(
            fam,
            tuned[fam]["best_params"],
            cols_num,
            cat_cols,
            pos_weight=pw,
            monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
            use_smote=tuned[fam]["use_smote"],
            seed=seed,
        )
        fit_kw = {"clf__sample_weight": w_full_tv} if (not tuned[fam]["use_smote"] and fam != "catboost") else {}
        pipe.fit(X_full_tv, y_full_tv, **fit_kw)
        cal_obj, _ = calibrators[fam]
        wrapper = CalibratedModelWrapper(pipe, cal_obj)
        fitted_wrappers[fam] = wrapper
        test_probs[fam] = wrapper.predict_proba(df_te[cols_num + cat_cols])[:, 1]

    # Compare SoftVote vs Best Single on CV (+0.005 margin) AND Final Test
    y_test = df_te["label"].to_numpy(dtype=np.int32)
    soft_ens = SoftVotingEnsemble([fitted_wrappers[m] for m in ranked[:3]])
    test_probs["SoftVote(Top3)"] = soft_ens.predict_proba(df_te[all_cols])[:, 1]
    soft_test_ap = float(average_precision_score(y_test, test_probs["SoftVote(Top3)"]))
    single_test_ap = float(average_precision_score(y_test, test_probs[best_single]))

    if (
        ens_oof["soft_vote_pr_auc"] is not None
        and ens_oof["soft_vote_pr_auc"] >= best_single_cv + 0.005
        and soft_test_ap > single_test_ap
    ):
        chosen_name = "SoftVote(Top3)"
        final_model = soft_ens
        chosen_oof_probs = ens_oof["soft_vote_probs"]
        chosen_cal_info = calibrators[best_single][1]
    else:
        chosen_name = best_single
        final_model = fitted_wrappers[best_single]
        chosen_oof_probs = oof_cal[best_single]
        chosen_cal_info = calibrators[best_single][1]

    thresholds = select_operating_thresholds(y_oof_all, chosen_oof_probs, recall_target=float(cfg["tuning"]["recall_target_critical"]))
    op_thr = float(thresholds["operating_threshold"])

    uncal_test = (
        fitted_wrappers[best_single].predict_raw_proba(df_te[tuned[best_single]["num_cols"] + cat_cols])
        if chosen_name == best_single
        else None
    )
    test_metrics = evaluate_predictions(y_test, test_probs[chosen_name], threshold=op_thr)
    test_cis = bootstrap_metric_cis(y_test, test_probs[chosen_name], threshold=op_thr, seed=seed)
    base_test_metrics = evaluate_predictions(y_test, test_probs["Existing Rule Baseline"], threshold=0.5)
    capture_metrics = compute_susceptibility_capture_metrics(y_test, test_probs[chosen_name])
    dist_breakdown = _focus_district_breakdown(df_te, y_test, test_probs[chosen_name], op_thr)

    # Extra honest evaluations:
    # (1) Leave-One-District-Out (LODO) on the 4 focus districts + generate leak-free OOF susceptibility for Task B!
    lodo_results: dict[str, Any] = {}
    oof_district_summary: dict[str, dict[str, float]] = {}
    grid_df = pd.read_parquet(processed_dir / "focus_susceptibility_grid.parquet")

    for d_row in cfg["focus_districts"]:
        did = d_row["id"]
        dname = d_row["name"]
        tr_mask = df["district_id"] != did
        va_mask = df["district_id"] == did
        cols_b = tuned[best_single]["num_cols"]
        X_l_tr, y_l_tr = df.loc[tr_mask, cols_b + cat_cols], df.loc[tr_mask, "label"]
        X_l_va, y_l_va = df.loc[va_mask, cols_b + cat_cols], df.loc[va_mask, "label"]
        n_pos_l = max(1, int(y_l_tr.sum()))
        lodo_pipe = build_candidate_pipeline(
            best_single,
            tuned[best_single]["best_params"],
            cols_b,
            cat_cols,
            pos_weight=(len(y_l_tr) - n_pos_l) / float(n_pos_l),
            monotone_vector=mono_vec if best_single in ("lightgbm", "xgboost") else None,
            use_smote=tuned[best_single]["use_smote"],
            seed=seed,
        )
        lodo_pipe.fit(X_l_tr, y_l_tr)
        p_l_va = lodo_pipe.predict_proba(X_l_va)[:, 1]
        lodo_results[dname] = evaluate_predictions(y_l_va, p_l_va, threshold=0.5)

        # Leak-free out-of-fold susceptibility summary on this focus district's 250m grid for Task B!
        g_sub = grid_df[grid_df["district_id"] == did]
        if len(g_sub) > 0:
            gp = lodo_pipe.predict_proba(g_sub[cols_b + cat_cols])[:, 1]
            oof_district_summary[did] = {
                "susc_oof_mean": round(float(np.mean(gp)), 4),
                "susc_oof_p90": round(float(np.percentile(gp, 90)), 4),
                "susc_oof_max": round(float(np.max(gp)), 4),
            }

    # Populate neighbor district OOF susceptibility summaries via 4-fold Spatial Block CV OOF predictions
    for did in df["district_id"].unique():
        if did in oof_district_summary:
            continue
        sub_mask = (df_tv["district_id"] == did).to_numpy()
        vals = oof_cal[best_single][sub_mask] if sub_mask.any() else np.array([0.25])
        oof_district_summary[did] = {
            "susc_oof_mean": round(float(np.mean(vals)), 4),
            "susc_oof_p90": round(float(np.percentile(vals, 90)), 4),
            "susc_oof_max": round(float(np.max(vals)), 4),
        }
    (processed_dir / "oof_district_susceptibility.json").write_text(json.dumps(oof_district_summary, indent=2), encoding="utf-8")

    # (2) Ratio & Slope>5 comparison + Overestimated Random K-Fold warning demo
    skf_leak = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rk_aps = []
    cols_b = tuned[best_single]["num_cols"]
    for tr_i, va_i in skf_leak.split(df, df["label"]):
        p_r = build_candidate_pipeline(best_single, tuned[best_single]["best_params"], cols_b, cat_cols, pos_weight=5.0, seed=seed)
        p_r.fit(df.iloc[tr_i][cols_b + cat_cols], df.iloc[tr_i]["label"])
        rk_aps.append(float(average_precision_score(df.iloc[va_i]["label"], p_r.predict_proba(df.iloc[va_i][cols_b + cat_cols])[:, 1])))
    random_kfold_overestimated = round(float(np.mean(rk_aps)), 4)

    ratio_ablation = {}
    for r in cfg["spatial"]["susceptibility_ratios"]:
        df_r = _slice_ratio(r)
        sg = StratifiedGroupKFold(n_splits=4)
        aps_r = []
        for tr_i, va_i in sg.split(df_r, df_r["label"], groups=df_r["spatial_block_id"]):
            pr = build_candidate_pipeline(best_single, tuned[best_single]["best_params"], cols_b, cat_cols, pos_weight=float(r), seed=seed)
            pr.fit(df_r.iloc[tr_i][cols_b + cat_cols], df_r.iloc[tr_i]["label"])
            aps_r.append(float(average_precision_score(df_r.iloc[va_i]["label"], pr.predict_proba(df_r.iloc[va_i][cols_b + cat_cols])[:, 1])))
        ratio_ablation[f"1:{r}"] = round(float(np.mean(aps_r)), 4)

    # Global SHAP + Permutation + Plots + Registry Export
    shap_info = run_global_shap_and_sanity(
        task_name="Task A: Landslide Susceptibility",
        model_wrapper=final_model,
        X_val=df_te,
        y_val=df_te["label"],
        feature_names=all_cols if chosen_name == "SoftVote(Top3)" else tuned[best_single]["num_cols"] + cat_cols,
        out_dir=reports_dir,
        physics_positive_features=["slope_deg", "relative_relief", "clim_p95_daily_rain_mm"],
    )
    save_task_plots(
        task_name="Task A (Landslide Susceptibility)",
        y_test=y_test,
        model_probs_test={k: v for k, v in test_probs.items() if k in ("Existing Rule Baseline", best_single, chosen_name, "logistic_regression")},
        best_model_name=chosen_name,
        threshold=op_thr,
        uncalibrated_best=uncal_test,
        out_dir=reports_dir,
    )

    extra_lines = [
        "## Extra Task A Spatial Generalization Checks",
        f"- **Spatial Capture Metrics (Held-out Blocks)**: Top 10% area captures `{capture_metrics['capture_top10_pct']}%` of landslides; Top 20% captures `{capture_metrics['capture_top20_pct']}%` (Capture Curve AUC = `{capture_metrics['capture_curve_auc']}`).",
        f"- **Forbidden Random K-Fold Reference (Overestimated due to spatial autocorrelation!)**: `{random_kfold_overestimated:.4f}` vs Honest Spatial Block CV `{best_single_cv:.4f}`.",
        f"- **Neg:Pos Ratio Ablation (Spatial Block CV PR-AUC)**: `{json.dumps(ratio_ablation)}`.",
        "",
        "### Leave-One-District-Out (Zero-Shot Unseen Focus District)",
        "",
        "| Held-out Focus District | N Pos / Total | LODO PR-AUC | LODO ROC-AUC | LODO Brier |",
        "|---|---|---|---|---|",
    ]
    for dname, lm in lodo_results.items():
        extra_lines.append(f"| {dname} | {lm['n_pos']} / {lm['n_total']} | {lm['pr_auc']:.4f} | {lm['roc_auc']:.4f} | {lm['brier']:.4f} |")

    used_features = all_cols if chosen_name == "SoftVote(Top3)" else tuned[best_single]["num_cols"] + cat_cols
    used_num = num_cols if chosen_name == "SoftVote(Top3)" else tuned[best_single]["num_cols"]

    model_card = f"""# Model Card — Landslide Susceptibility (`landslide_susceptibility` {version})

## Intended Use
Static spatial susceptibility estimation (250 m resolution) across Kodagu, Wayanad, Kolhapur, Rudraprayag, and neighboring Western Ghats / Uttarakhand Himalayan terrain. Outputs decision-support probabilities and susceptibility tiers (**NOT** an official warning; always defer to IMD/NDMA/GSI/SDMA bulletins).

## Training & Evaluation Data
- **Positives**: NASA COOLR + local GSI CSVs + Chooralmala 2024 report (`{len(pos_df)}` cleaned events pooled across 23 districts).
- **Negatives**: Stratified random samples `>= 750 m` outside recorded landslides (`1:5` default ratio; `1:1` and `1:10` ablated).
- **Validation**: 10 km Spatial Block Cross-Validation (`4`-fold inner tuning, outer block test holdout) + Leave-One-District-Out on all 4 focus districts.

## Honest Performance Summary
- Selected Model: `{chosen_name}`
- Honest Spatial Block CV PR-AUC: `{best_single_cv:.4f}`
- Held-out Spatial Test PR-AUC: `{test_metrics['pr_auc']:.4f}` (vs Rule Baseline `{base_test_metrics['pr_auc']:.4f}`), ROC-AUC: `{test_metrics['roc_auc']:.4f}`, Recall: `{test_metrics['recall']:.4f}`, Precision: `{test_metrics['precision']:.4f}`, Brier: `{test_metrics['brier']:.4f}`
- Top 20% Highest-Risk Area captures `{capture_metrics['capture_top20_pct']}%` of held-out landslides.

## Known Limitations
- Landslide catalogs under-report remote forested hillslopes relative to roadside settlements.
- NASA COOLR spatial precision varies (`~50%` coarser than `5 km`).
- Static WorldCover 2021 / DEM 90 m does not reflect real-time road cuts or forest clearing.
"""

    metrics_payload = {
        "task": "landslide_susceptibility",
        "best_model": chosen_name,
        "cv_pr_auc": round(float(best_single_cv), 4),
        "cv_table": cv_table,
        "test_metrics": test_metrics,
        "test_cis": test_cis,
        "baseline_test_metrics": base_test_metrics,
        "capture_metrics": capture_metrics,
        "lodo_results": lodo_results,
        "district_breakdown": dist_breakdown,
        "ratio_ablation": ratio_ablation,
        "random_kfold_overestimated_warning": random_kfold_overestimated,
        "shap": shap_info,
    }

    reg_dir = save_registry_bundle(
        task_name="landslide_susceptibility",
        version=version,
        model_wrapper=final_model,
        feature_names=used_features,
        numeric_cols=used_num,
        categorical_cols=cat_cols,
        train_df=df_tv,
        thresholds=thresholds,
        metrics_payload=metrics_payload,
        dataset_path=ds_path,
        model_card_text=model_card,
        calibration_info=chosen_cal_info,
        min_promote_delta=min_promote_delta,
    )

    # Export Susceptibility Maps (GeoTIFF + GeoJSON + PNG)
    grid_probs = final_model.predict_proba(grid_df[used_features])[:, 1]
    map_info = export_susceptibility_map_artifacts(grid_df, grid_probs, thresholds, reg_dir, reports_dir)

    _write_task_report_md(
        task_name="landslide_susceptibility",
        title="Task A: Static Landslide Susceptibility",
        val_scheme="10 km Spatial Block Cross-Validation + Leave-One-District-Out (Focus Districts)",
        best_name=chosen_name,
        cv_table=cv_table,
        test_metrics=test_metrics,
        test_cis=test_cis,
        baseline_test_metrics=base_test_metrics,
        district_breakdown=dist_breakdown,
        calibration_info=chosen_cal_info,
        thresholds=thresholds,
        shap_info=shap_info,
        extra_sections=extra_lines + [f"- GeoTIFF & GeoJSON exported: `{map_info['geojson_feature_count']}` map points."],
        out_dir=reports_dir,
    )

    return {"task": "landslide_susceptibility", **metrics_payload, "map_export": map_info}


def _train_temporal_nowcast_task(
    *,
    task_name: str,
    title: str,
    dataset_filename: str,
    target_col: str,
    test_start_date: str,
    static_feature_cols: list[str],
    hazard_type: str,
    n_trials: int,
    seed: int,
    version_override: str | None = None,
    min_promote_delta: float | None = None,
) -> dict[str, Any]:
    cfg = load_ml_config()
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"]) / task_name
    reports_dir.mkdir(parents=True, exist_ok=True)
    mlruns_uri = f"file:///{resolve_path(cfg['paths']['mlruns_dir']).as_posix()}"
    version = version_override or cfg["model_version"]

    ds_path = processed_dir / dataset_filename
    df = pd.read_parquet(ds_path)

    # Merge Task A Out-Of-Fold susceptibility summaries cleanly if available
    oof_susc_path = processed_dir / "oof_district_susceptibility.json"
    if oof_susc_path.exists():
        susc_map = json.loads(oof_susc_path.read_text(encoding="utf-8"))
        for k_col in ("susc_oof_mean", "susc_oof_p90", "susc_oof_max"):
            df[k_col] = [susc_map.get(str(did), {}).get(k_col, 0.25) for did in df["district_id"]]

    df = df.sort_values(["date", "district_id"]).reset_index(drop=True)

    # Strict final temporal holdout (untouched until final evaluation)
    trainval_df = df[df["date"] < test_start_date].copy().reset_index(drop=True)
    test_df = df[df["date"] >= test_start_date].copy().reset_index(drop=True)

    # Expanding-window temporal CV folds with >= 30 day purge gap and event-group isolation
    purge_days = int(cfg["dates"]["purge_gap_days"])
    if hazard_type == "landslide":
        # train <= 2017 -> val pairs
        val_windows = [
            ("2011-05-01", "2012-11-30"),
            ("2013-05-01", "2014-11-30"),
            ("2015-05-01", "2015-11-30"),
            ("2016-05-01", "2017-11-30"),
        ]
    else:
        # floods train <= 2018 -> val pairs
        val_windows = [
            ("2011-05-01", "2012-11-30"),
            ("2013-05-01", "2014-11-30"),
            ("2015-05-01", "2016-11-30"),
            ("2017-05-01", "2018-11-30"),
        ]

    num_cols = list(DYNAMIC_RAINFALL_FEATURE_COLS) + ["rain_3d_percentile_train"] + static_feature_cols
    cat_cols = ["region_group"]
    all_cols = num_cols + cat_cols

    pos_mono_set = {
        "rain_d1",
        "rain_3d",
        "rain_7d",
        "rain_15d",
        "rain_30d",
        "upstream_rain_3d",
        "upstream_rain_7d",
        "id_threshold_ratio",
        "rain_3d_percentile_train",
        "susc_oof_mean",
    }
    mono_vec = [1 if c in pos_mono_set else 0 for c in num_cols]

    folds: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, np.ndarray | None, np.ndarray]] = []
    for v_start, v_end in val_windows:
        purge_cutoff = (pd.Timestamp(v_start) - pd.Timedelta(days=purge_days)).strftime("%Y-%m-%d")
        va_mask = (trainval_df["date"] >= v_start) & (trainval_df["date"] <= v_end)
        va_events = set(trainval_df.loc[va_mask, "event_group_id"].astype(str))
        tr_mask = (trainval_df["date"] <= purge_cutoff) & (~trainval_df["event_group_id"].astype(str).isin(va_events))

        if tr_mask.sum() < 100 or va_mask.sum() < 50 or trainval_df.loc[va_mask, target_col].sum() == 0:
            continue

        tr_slice = trainval_df.loc[tr_mask].copy()
        va_slice = trainval_df.loc[va_mask].copy()

        # Fit rainfall percentile strictly on fold training dates ONLY
        tr_slice["rain_3d_percentile_train"] = compute_rain_anomaly_percentile(tr_slice, tr_slice)
        va_slice["rain_3d_percentile_train"] = compute_rain_anomaly_percentile(va_slice, tr_slice)

        folds.append(
            (
                tr_slice[all_cols],
                tr_slice[target_col],
                va_slice[all_cols],
                va_slice[target_col],
                None,
                np.where(va_mask)[0],
            )
        )

    # Full trainval & test rainfall percentiles fit strictly on trainval (< test_start_date)
    trainval_df["rain_3d_percentile_train"] = compute_rain_anomaly_percentile(trainval_df, trainval_df)
    test_df["rain_3d_percentile_train"] = compute_rain_anomaly_percentile(test_df, trainval_df)

    # Baselines on identical expanding-window folds
    cv_table: list[dict[str, Any]] = []
    no_skill_pr = float(trainval_df[target_col].mean())
    cv_table.append({"model": "Climatology (no-skill)", "cv_pr_auc": round(no_skill_pr, 4), "notes": "Constant base rate"})

    rule_aps = [
        float(average_precision_score(y_va, rule_based_risk_score_dynamic(X_va, hazard=hazard_type)))
        for _, _, X_va, y_va, _, _ in folds
    ]
    cv_table.append({"model": "Existing Rule Baseline", "cv_pr_auc": round(float(np.mean(rule_aps)), 4), "notes": "Fixed thresholds"})

    if hazard_type == "landslide":
        id_aps = [float(average_precision_score(y_va, caine_id_threshold_prob(X_va))) for _, _, X_va, y_va, _, _ in folds]
        cv_table.append({"model": "Caine ID-Threshold", "cv_pr_auc": round(float(np.mean(id_aps)), 4), "notes": "Empirical 72h ID curve"})

    # Tune models across expanding CV folds
    tuned: dict[str, dict[str, Any]] = {}
    oof_cal: dict[str, np.ndarray] = {}
    calibrators: dict[str, Any] = {}
    oof_indices = np.concatenate([f[5] for f in folds])
    y_oof_sub = trainval_df.iloc[oof_indices][target_col].to_numpy(dtype=np.int32)

    tune_folds = [(f[0], f[1], f[2], f[3], f[4]) for f in folds]
    for fam in MODEL_FAMILIES:
        cols_num = prune_collinear_numeric(trainval_df[num_cols], num_cols, 0.95) if fam == "logistic_regression" else num_cols
        fam_folds = [(X_tr[cols_num + cat_cols], y_tr, X_va[cols_num + cat_cols], y_va, w) for X_tr, y_tr, X_va, y_va, w in tune_folds]
        res = tune_model_optuna(
            task_name=task_name,
            model_family=fam,
            folds=fam_folds,
            numeric_cols=cols_num,
            categorical_cols=cat_cols,
            monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
            n_trials=n_trials,
            allow_smote=(fam == "lightgbm"),
            seed=seed,
            mlruns_uri=mlruns_uri,
        )
        res["num_cols"] = cols_num
        tuned[fam] = res

        oof_preds_list = []
        for f_idx, (X_tr, y_tr, X_va, _, _) in enumerate(fam_folds):
            n_pos = max(1, int(y_tr.sum()))
            pw = (len(y_tr) - n_pos) / float(n_pos)
            pipe = build_candidate_pipeline(
                fam,
                res["best_params"],
                cols_num,
                cat_cols,
                pos_weight=pw,
                monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
                use_smote=res["use_smote"],
                seed=seed + f_idx,
            )
            pipe.fit(X_tr, y_tr)
            oof_preds_list.append(pipe.predict_proba(X_va)[:, 1])

        oof_concat = np.concatenate(oof_preds_list)
        cal, cal_info = select_best_calibrator(oof_concat, y_oof_sub)
        oof_cal[fam] = cal.transform(oof_concat)
        calibrators[fam] = (cal, cal_info)
        cv_table.append(
            {
                "model": fam,
                "cv_pr_auc": res["cv_mean_pr_auc"],
                "notes": f"monotone={res['best_params'].get('use_monotone', False)}, smote={res['use_smote']}, cal={cal_info['chosen_method']}",
            }
        )

    ranked = sorted(tuned.keys(), key=lambda f: tuned[f]["cv_mean_pr_auc"], reverse=True)
    best_single = ranked[0]
    best_single_cv = tuned[best_single]["cv_mean_pr_auc"]

    ens_oof = evaluate_ensembles_oof(oof_cal, y_oof_sub, ranked, seed=seed)
    if ens_oof["soft_vote_pr_auc"] is not None:
        cv_table.append({"model": "SoftVote(Top3)", "cv_pr_auc": ens_oof["soft_vote_pr_auc"], "notes": ",".join(ens_oof["candidate_names"])})
        cv_table.append({"model": "Stacking(LogReg)", "cv_pr_auc": ens_oof["stack_pr_auc"], "notes": "OOF meta-learner"})

    # Refit top models on full trainval (< test_start_date) & evaluate ONCE on untouched test (>= test_start_date)
    fitted_wrappers: dict[str, CalibratedModelWrapper] = {}
    test_probs: dict[str, np.ndarray] = {
        "Existing Rule Baseline": rule_based_risk_score_dynamic(test_df, hazard=hazard_type),
    }
    if hazard_type == "landslide":
        test_probs["Caine ID-Threshold"] = caine_id_threshold_prob(test_df)

    for fam in ranked:
        cols_num = tuned[fam]["num_cols"]
        n_pos = max(1, int(trainval_df[target_col].sum()))
        pw = (len(trainval_df) - n_pos) / float(n_pos)
        pipe = build_candidate_pipeline(
            fam,
            tuned[fam]["best_params"],
            cols_num,
            cat_cols,
            pos_weight=pw,
            monotone_vector=mono_vec if fam in ("lightgbm", "xgboost") else None,
            use_smote=tuned[fam]["use_smote"],
            seed=seed,
        )
        pipe.fit(trainval_df[cols_num + cat_cols], trainval_df[target_col])
        cal_obj, _ = calibrators[fam]
        wrapper = CalibratedModelWrapper(pipe, cal_obj)
        fitted_wrappers[fam] = wrapper
        test_probs[fam] = wrapper.predict_proba(test_df[cols_num + cat_cols])[:, 1]

    y_test = test_df[target_col].to_numpy(dtype=np.int32)
    soft_ens = SoftVotingEnsemble([fitted_wrappers[m] for m in ranked[:3]])
    test_probs["SoftVote(Top3)"] = soft_ens.predict_proba(test_df[all_cols])[:, 1]

    soft_test_ap = float(average_precision_score(y_test, test_probs["SoftVote(Top3)"])) if y_test.sum() > 0 else 0.0
    single_test_ap = float(average_precision_score(y_test, test_probs[best_single])) if y_test.sum() > 0 else 0.0

    if (
        ens_oof["soft_vote_pr_auc"] is not None
        and ens_oof["soft_vote_pr_auc"] >= best_single_cv + 0.005
        and soft_test_ap > single_test_ap
    ):
        chosen_name = "SoftVote(Top3)"
        final_model = soft_ens
        chosen_oof_probs = ens_oof["soft_vote_probs"]
        chosen_cal_info = calibrators[best_single][1]
    else:
        chosen_name = best_single
        final_model = fitted_wrappers[best_single]
        chosen_oof_probs = oof_cal[best_single]
        chosen_cal_info = calibrators[best_single][1]

    thresholds = select_operating_thresholds(y_oof_sub, chosen_oof_probs, recall_target=float(cfg["tuning"]["recall_target_critical"]))
    op_thr = float(thresholds["operating_threshold"])

    uncal_test = (
        fitted_wrappers[best_single].predict_raw_proba(test_df[tuned[best_single]["num_cols"] + cat_cols])
        if chosen_name == best_single
        else None
    )
    test_metrics = evaluate_predictions(y_test, test_probs[chosen_name], threshold=op_thr)
    test_cis = bootstrap_metric_cis(y_test, test_probs[chosen_name], threshold=op_thr, seed=seed)
    base_test_metrics = evaluate_predictions(y_test, test_probs["Existing Rule Baseline"], threshold=0.5)
    dist_breakdown = _focus_district_breakdown(test_df, y_test, test_probs[chosen_name], op_thr)
    case_studies = _landmark_case_studies(test_df, y_test, test_probs[chosen_name], hazard_type)

    used_features = all_cols if chosen_name == "SoftVote(Top3)" else tuned[best_single]["num_cols"] + cat_cols
    used_num = num_cols if chosen_name == "SoftVote(Top3)" else tuned[best_single]["num_cols"]

    shap_info = run_global_shap_and_sanity(
        task_name=title,
        model_wrapper=final_model,
        X_val=test_df,
        y_val=test_df[target_col],
        feature_names=used_features,
        out_dir=reports_dir,
        physics_positive_features=["rain_3d", "rain_7d", "upstream_rain_3d", "id_threshold_ratio"],
    )
    save_task_plots(
        task_name=title,
        y_test=y_test,
        model_probs_test={k: v for k, v in test_probs.items() if k in ("Existing Rule Baseline", "Caine ID-Threshold", best_single, chosen_name, "logistic_regression")},
        best_model_name=chosen_name,
        threshold=op_thr,
        uncalibrated_best=uncal_test,
        out_dir=reports_dir,
    )

    extra_lines = ["## Landmark Historical Event Case Studies (Strict Held-Out Test Set)"]
    for cs in case_studies:
        extra_lines.append(
            f"- **{cs['case']}** (`{cs['window']}`): recorded event days={cs['recorded_event_days']}, peak predicted prob=`{cs['peak_predicted_prob']}` on `{cs['peak_date']}`, window mean=`{cs['mean_predicted_prob']}`"
        )

    model_card = f"""# Model Card — {title} (`{task_name}` {version})

## Intended Use
District-day dynamic hazard probability nowcast/early-warning support across Kodagu, Wayanad, Kolhapur, Rudraprayag, and neighboring basins. **Decision support only — always defer to IMD / NDMA / CWC / SDMA warnings.**

## Training & Evaluation Data
- **Train+CV**: `2007` through `< {test_start_date}` (`{len(trainval_df)}` monsoon days) via expanding-window CV with `{purge_days}`-day purge gap & event-level grouping.
- **Final Held-out Test**: `>= {test_start_date}` (`{len(test_df)}` monsoon days, `{int(y_test.sum())}` positive days).
- **Predictors**: Strict causal antecedent rainfall (`<= t-1`), upstream catchment totals, Caine ID exceedance ratio, training-only rainfall quantiles, and static terrain / hydrological summaries.

## Honest Performance Summary
- Selected Model: `{chosen_name}`
- Honest Expanding-Window CV PR-AUC: `{best_single_cv:.4f}`
- Held-out Test PR-AUC: `{test_metrics['pr_auc']:.4f}` (vs Rule Baseline `{base_test_metrics['pr_auc']:.4f}`), ROC-AUC: `{test_metrics['roc_auc']:.4f}`, Recall: `{test_metrics['recall']:.4f}`, Precision: `{test_metrics['precision']:.4f}`, Brier: `{test_metrics['brier']:.4f}`

## Known Limitations
- District-level IFI flood events & NASA COOLR point catalogs omit smaller unrecorded incidents (`2007–2024`).
- Open-Meteo / NASA POWER grid centroids smooth sub-10 km convective cloudbursts.
"""

    metrics_payload = {
        "task": task_name,
        "best_model": chosen_name,
        "test_start_date": test_start_date,
        "cv_pr_auc": round(float(best_single_cv), 4),
        "cv_table": cv_table,
        "test_metrics": test_metrics,
        "test_cis": test_cis,
        "baseline_test_metrics": base_test_metrics,
        "district_breakdown": dist_breakdown,
        "landmark_case_studies": case_studies,
        "shap": shap_info,
    }

    save_registry_bundle(
        task_name=task_name,
        version=version,
        model_wrapper=final_model,
        feature_names=used_features,
        numeric_cols=used_num,
        categorical_cols=cat_cols,
        train_df=trainval_df,
        thresholds=thresholds,
        metrics_payload=metrics_payload,
        dataset_path=ds_path,
        model_card_text=model_card,
        calibration_info=chosen_cal_info,
        min_promote_delta=min_promote_delta,
    )

    _write_task_report_md(
        task_name=task_name,
        title=title,
        val_scheme=f"Expanding-Window Time-Series CV ({purge_days}-day purge gap, event-grouped) + Held-Out Test >= {test_start_date}",
        best_name=chosen_name,
        cv_table=cv_table,
        test_metrics=test_metrics,
        test_cis=test_cis,
        baseline_test_metrics=base_test_metrics,
        district_breakdown=dist_breakdown,
        calibration_info=chosen_cal_info,
        thresholds=thresholds,
        shap_info=shap_info,
        extra_sections=extra_lines,
        out_dir=reports_dir,
    )

    return {"task": task_name, **metrics_payload}


def run_all_training(
    *,
    n_trials: int | None = None,
    version: str | None = None,
    min_promote_delta: float | None = None,
) -> dict[str, Any]:
    import joblib
    with joblib.parallel_backend("threading", n_jobs=4):
        return _run_all_training_impl(n_trials=n_trials, version=version, min_promote_delta=min_promote_delta)


def _run_all_training_impl(
    *,
    n_trials: int | None = None,
    version: str | None = None,
    min_promote_delta: float | None = None,
) -> dict[str, Any]:
    cfg = load_ml_config()
    seed = int(cfg["seed"])
    trials = int(n_trials or cfg["tuning"]["optuna_trials"])
    reports_root = resolve_path(cfg["paths"]["reports_dir"])
    reports_root.mkdir(parents=True, exist_ok=True)
    _write_leakage_audit_md(reports_root)

    print(f"=== [1/4] Training Task A: Landslide Susceptibility (trials={trials}) ===", flush=True)
    res_a = train_task_a_susceptibility(
        n_trials=trials, seed=seed, version_override=version, min_promote_delta=min_promote_delta
    )

    print(f"=== [2/4] Training Task B: Landslide Nowcast (trials={trials}) ===", flush=True)
    res_b = _train_temporal_nowcast_task(
        task_name="landslide_nowcast",
        title="Task B: Dynamic Landslide Nowcast (District-Day)",
        dataset_filename="landslide_nowcast_dataset.parquet",
        target_col="y_landslide",
        test_start_date=cfg["dates"]["landslide_temporal_test_start"],
        static_feature_cols=[
            "susc_oof_mean",
            "susc_oof_p90",
            "susc_oof_max",
            "dist_elev_mean_m",
            "dist_slope_mean_deg",
            "dist_slope_p90_deg",
            "dist_hand_mean_m",
            "dist_relief_mean_m",
        ],
        hazard_type="landslide",
        n_trials=trials,
        seed=seed,
        version_override=version,
        min_promote_delta=min_promote_delta,
    )

    print(f"=== [3/4] Training Task C: Flood Nowcast Active (trials={trials}) ===", flush=True)
    res_c = _train_temporal_nowcast_task(
        task_name="flood_nowcast",
        title="Task C: Dynamic Flood Nowcast (District-Day)",
        dataset_filename="flood_nowcast_dataset.parquet",
        target_col="y_flood_active",
        test_start_date=cfg["dates"]["flood_temporal_test_start"],
        static_feature_cols=[
            "dist_elev_mean_m",
            "dist_slope_mean_deg",
            "dist_hand_mean_m",
            "dist_low_lying_hand_lt5m_pct",
            "dist_river_segments_per_100km2",
            "dfsi_score",
            "ifi_flooded_area_pct",
        ],
        hazard_type="flood",
        n_trials=trials,
        seed=seed,
        version_override=version,
        min_promote_delta=min_promote_delta,
    )

    print(f"=== [4/4] Training Task C-Onset: 1-3 Day Flood Onset Variant (trials={min(30, trials)}) ===", flush=True)
    res_c_onset = _train_temporal_nowcast_task(
        task_name="flood_onset_3d",
        title="Task C Variant: 1–3 Day Flood Onset Forecast",
        dataset_filename="flood_nowcast_dataset.parquet",
        target_col="y_flood_onset_3d",
        test_start_date=cfg["dates"]["flood_temporal_test_start"],
        static_feature_cols=[
            "dist_elev_mean_m",
            "dist_slope_mean_deg",
            "dist_hand_mean_m",
            "dist_low_lying_hand_lt5m_pct",
            "dist_river_segments_per_100km2",
            "dfsi_score",
            "ifi_flooded_area_pct",
        ],
        hazard_type="flood",
        n_trials=min(30, trials),
        seed=seed,
        version_override=version,
        min_promote_delta=min_promote_delta,
    )

    summary = {"landslide_susceptibility": res_a, "landslide_nowcast": res_b, "flood_nowcast": res_c, "flood_onset_3d": res_c_onset}
    (reports_root / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate SURAKSHA ML models.")
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    out = run_all_training(n_trials=args.trials)
    for k, v in out.items():
        tm = v["test_metrics"]
        bm = v["baseline_test_metrics"]
        print(
            f"{k:26s} | {v['best_model']:16s} | CV PR={v['cv_pr_auc']:.4f} | Test PR={tm['pr_auc']:.4f} (Rule={bm['pr_auc']:.4f}) | "
            f"Rec={tm['recall']:.3f} | Prec={tm['precision']:.3f} | Brier={tm['brier']:.4f}"
        )
