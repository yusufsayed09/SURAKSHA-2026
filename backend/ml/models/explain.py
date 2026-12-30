from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "reports" / "_mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

FEATURE_UNITS: dict[str, tuple[str, str]] = {
    "elevation_m": ("Elevation", "m"),
    "slope_deg": ("Terrain slope", "°"),
    "aspect_sin": ("Aspect (sin)", ""),
    "aspect_cos": ("Aspect (cos)", ""),
    "plan_curvature": ("Plan curvature", "/100m"),
    "profile_curvature": ("Profile curvature", "/100m"),
    "tpi": ("Topographic Position Index", "m"),
    "tri": ("Terrain Ruggedness Index", "m"),
    "roughness": ("Surface roughness", "m"),
    "relative_relief": ("Relative relief (7×7)", "m"),
    "twi": ("Topographic Wetness Index", ""),
    "flow_acc_log": ("Log flow accumulation", ""),
    "hand_m": ("Height above nearest drainage", "m"),
    "slope_mean_3x3": ("3×3 mean slope", "°"),
    "slope_mean_5x5": ("5×5 mean slope", "°"),
    "relief_mean_5x5": ("5×5 mean relief", "m"),
    "dist_to_river_km": ("Distance to river", "km"),
    "dist_to_road_km": ("Distance to road", "km"),
    "river_density_5km_pts": ("River density (5 km)", "pts"),
    "road_density_5km_pts": ("Road density (5 km)", "pts"),
    "nearest_stream_order": ("Nearest stream order", ""),
    "lc_code": ("ESA WorldCover class", ""),
    "lc_tree_frac_5x5": ("Tree cover fraction", ""),
    "lc_builtup_frac_5x5": ("Built-up fraction", ""),
    "lc_bare_frac_5x5": ("Bare/sparse fraction", ""),
    "lc_cropland_frac_5x5": ("Cropland fraction", ""),
    "lc_water_frac_5x5": ("Water/wetland fraction", ""),
    "soil_clay_g_kg": ("Soil clay (5–15 cm)", "g/kg"),
    "soil_sand_g_kg": ("Soil sand (5–15 cm)", "g/kg"),
    "soil_silt_g_kg": ("Soil silt (5–15 cm)", "g/kg"),
    "soil_bulk_density_cg_cm3": ("Soil bulk density", "cg/cm³"),
    "clim_mean_annual_rain_mm": ("Mean annual rainfall", "mm"),
    "clim_mean_jjas_rain_mm": ("Mean monsoon (JJAS) rainfall", "mm"),
    "clim_p95_daily_rain_mm": ("95th pct daily rainfall", "mm"),
    "rain_d1": ("24h antecedent rainfall", "mm"),
    "rain_3d": ("72h antecedent rainfall", "mm"),
    "rain_7d": ("7-day rainfall", "mm"),
    "rain_15d": ("15-day rainfall", "mm"),
    "rain_30d": ("30-day rainfall", "mm"),
    "log1p_rain_3d": ("Log(1 + 72h rain)", ""),
    "log1p_rain_30d": ("Log(1 + 30d rain)", ""),
    "rain_ratio_3d_30d": ("3d / 30d rain surge ratio", ""),
    "max_1d_in_7d": ("Max 1-day rain (7d window)", "mm"),
    "max_3d_in_15d": ("Max 3-day rain (15d window)", "mm"),
    "consecutive_wet_days": ("Consecutive wet days", "days"),
    "et0_7d_sum": ("7-day evapotranspiration", "mm"),
    "moisture_surplus_15d": ("15-day moisture surplus", "mm"),
    "upstream_rain_3d": ("Upstream catchment 72h rain", "mm"),
    "upstream_rain_7d": ("Upstream catchment 7d rain", "mm"),
    "id_threshold_ratio": ("Caine ID threshold ratio", "×"),
    "rain_3d_percentile_train": ("72h rainfall climatology percentile", ""),
    "susc_oof_mean": ("District mean landslide susceptibility", ""),
    "susc_oof_p90": ("District 90th-pct susceptibility", ""),
    "susc_oof_max": ("District peak susceptibility", ""),
    "dist_elev_mean_m": ("District mean elevation", "m"),
    "dist_slope_mean_deg": ("District mean slope", "°"),
    "dist_slope_p90_deg": ("District 90th-pct slope", "°"),
    "dist_hand_mean_m": ("District mean HAND", "m"),
    "dist_low_lying_hand_lt5m_pct": ("Low-lying area (HAND <= 5m)", "%"),
    "dist_relief_mean_m": ("District mean relative relief", "m"),
    "dist_river_segments_per_100km2": ("River density", "/100km²"),
    "dfsi_score": ("District Flood Severity Index", ""),
    "ifi_flooded_area_pct": ("Historical flooded area", "%"),
    "doy_sin": ("Seasonality (sin)", ""),
    "doy_cos": ("Seasonality (cos)", ""),
    "day_of_monsoon": ("Day of monsoon season", "d"),
    "region_group": ("Physiographic region", ""),
}


def format_plain_factor(feature_name: str, value: Any, contribution: float) -> dict[str, Any]:
    label, unit = FEATURE_UNITS.get(feature_name, (feature_name.replace("_", " "), ""))
    sign = "+" if contribution >= 0 else ""
    if isinstance(value, (int, float, np.floating, np.integer)) and np.isfinite(float(value)):
        val_fmt = f"{float(value):.1f}" if abs(float(value)) < 100 else f"{float(value):.0f}"
        val_clean: Any = round(float(value), 3)
    else:
        val_fmt = str(value)
        val_clean = str(value)
    unit_str = f" {unit}" if unit else ""
    return {
        "feature": feature_name,
        "value": val_clean,
        "unit": unit or None,
        "contribution": round(float(contribution), 4),
        "text": f"{label} {val_fmt}{unit_str} ({sign}{contribution:.2f})",
    }


def _positive_shap_2d(sv: Any) -> np.ndarray:
    """Normalize SHAP output across list, 2D (n, f), and 3D (n, f, 2) binary formats."""
    if isinstance(sv, list):
        sv = sv[-1]
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def explain_single_prediction(
    model_wrapper: Any,
    row_df: pd.DataFrame,
    feature_names: list[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """
    Compute top-K plain-language contributing features for an inference row using TreeExplainer
    when underlying estimator is a tree/GBM inside a sklearn Pipeline, or linear coef / sensitivity fallback.
    """
    pipe = getattr(model_wrapper, "estimator", model_wrapper)
    if hasattr(pipe, "models"):  # Ensemble wrapper -> use first base model for SHAP explanation
        pipe = getattr(pipe.models[0], "estimator", pipe.models[0])

    try:
        pre = pipe.named_steps.get("pre")
        clf = pipe.named_steps.get("clf")
        X_trans = pre.transform(row_df[feature_names])
        try:
            trans_names = list(pre.get_feature_names_out())
        except Exception:
            trans_names = [f"f_{i}" for i in range(X_trans.shape[1])]

        if hasattr(clf, "feature_importances_") and "CatBoost" not in type(clf).__name__:
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
            vals = _positive_shap_2d(sv)[0]
        elif hasattr(clf, "coef_"):
            coef = np.asarray(clf.coef_)[0]
            vals = coef * np.asarray(X_trans)[0]
        else:
            # Fast perturbation sensitivity fallback (supports CatBoost & calibrated models)
            base_p = float(pipe.predict_proba(row_df[feature_names])[:, 1][0])
            contribs = []
            for col in feature_names:
                perturbed = row_df[feature_names].copy()
                val = perturbed[col].iloc[0]
                if isinstance(val, (int, float, np.floating, np.integer)):
                    perturbed[col] = 0.0
                    p_zero = float(pipe.predict_proba(perturbed)[:, 1][0])
                    contribs.append((col, base_p - p_zero))
                else:
                    contribs.append((col, 0.0))
            contribs.sort(key=lambda x: abs(x[1]), reverse=True)
            return [format_plain_factor(c, row_df[c].iloc[0], w) for c, w in contribs[:top_k]]

        # Collapse one-hot / transformed names back to original feature_names cleanly
        agg: dict[str, float] = {f: 0.0 for f in feature_names}
        for tname, s_val in zip(trans_names, vals):
            clean = tname.replace("num__", "").replace("cat__", "")
            matched = next((f for f in feature_names if clean == f or clean.startswith(f + "_")), None)
            if matched:
                agg[matched] += float(s_val)
        ordered = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return [format_plain_factor(f, row_df[f].iloc[0], c) for f, c in ordered[:top_k]]
    except Exception:
        return []


def run_global_shap_and_sanity(
    *,
    task_name: str,
    model_wrapper: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_names: list[str],
    out_dir: Path,
    physics_positive_features: list[str],
) -> dict[str, Any]:
    """
    Generate global SHAP summary + top feature dependence plots, permutation importance,
    and physics direction sanity checks.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = getattr(model_wrapper, "estimator", model_wrapper)
    if hasattr(pipe, "models"):
        pipe = getattr(pipe.models[0], "estimator", pipe.models[0])

    # Stratified deterministic subsample ensuring positives are represented for permutation & SHAP
    rng = np.random.RandomState(42)
    y_arr = np.asarray(y_val, dtype=np.int32)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    if len(pos_idx) > 180:
        pos_idx = rng.choice(pos_idx, size=180, replace=False)
    neg_take = min(len(neg_idx), max(420, 600 - len(pos_idx)))
    if len(neg_idx) > neg_take:
        neg_idx = rng.choice(neg_idx, size=neg_take, replace=False)
    sel = np.sort(np.concatenate([pos_idx, neg_idx])) if len(pos_idx) or len(neg_idx) else np.arange(min(600, len(X_val)))
    X_sub = X_val[feature_names].iloc[sel].copy()
    y_sub = y_val.iloc[sel].copy()

    # 1. Permutation importance on stratified validation subset
    def _ap_scorer(est: Any, X_in: Any, y_in: Any) -> float:
        y_np = np.asarray(y_in, dtype=np.int32)
        if y_np.sum() == 0:
            return 0.0
        return float(average_precision_score(y_np, est.predict_proba(X_in)[:, 1]))

    perm = permutation_importance(
        model_wrapper,
        X_sub,
        y_sub,
        scoring=_ap_scorer,
        n_repeats=5,
        random_state=42,
    )
    perm_df = pd.DataFrame(
        {
            "feature": feature_names,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    # 2. SHAP TreeExplainer or Kernel/Linear on transformed matrix
    shap_summary: list[dict[str, Any]] = []
    physics_checks: list[dict[str, Any]] = []

    try:
        pre = pipe.named_steps["pre"]
        clf = pipe.named_steps["clf"]
        X_trans = pre.transform(X_sub)
        try:
            trans_names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
        except Exception:
            trans_names = [f"f_{i}" for i in range(X_trans.shape[1])]

        if "Logistic" in type(clf).__name__:
            explainer = shap.LinearExplainer(clf, X_trans)
            sv = explainer.shap_values(X_trans)
        else:
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
        sv_arr = _positive_shap_2d(sv)

        # Collapse SHAP back to original feature columns
        orig_sv = pd.DataFrame(0.0, index=X_sub.index, columns=feature_names)
        for j, tn in enumerate(trans_names):
            matched = next((f for f in feature_names if tn == f or tn.startswith(f + "_")), None)
            if matched:
                orig_sv[matched] += sv_arr[:, j]

        mean_abs = orig_sv.abs().mean().sort_values(ascending=False)
        for f_name, imp in mean_abs.items():
            shap_summary.append({"feature": f_name, "mean_abs_shap": round(float(imp), 5)})

        # Global SHAP beeswarm summary plot
        plt.figure(figsize=(9, 6))
        shap.summary_plot(orig_sv.to_numpy(), X_sub, feature_names=feature_names, max_display=12, show=False)
        plt.title(f"{task_name} — Global SHAP Summary (Top 12)")
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary.png", dpi=140)
        plt.close("all")

        # Dependence plot for top 2 numerical features
        top_num = [f for f in mean_abs.index if pd.api.types.is_numeric_dtype(X_sub[f])][:2]
        if top_num:
            fig, axes = plt.subplots(1, len(top_num), figsize=(5 * len(top_num), 4))
            if len(top_num) == 1:
                axes = [axes]
            for ax, fn in zip(axes, top_num):
                ax.scatter(X_sub[fn], orig_sv[fn], alpha=0.45, s=14, c="#0284c7")
                ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
                ax.set_xlabel(fn)
                ax.set_ylabel("SHAP contribution (log-odds)")
                ax.set_title(f"Dependence: {fn}")
            plt.tight_layout()
            plt.savefig(out_dir / "shap_dependence_top2.png", dpi=140)
            plt.close(fig)

        # Physics sanity check: correlation between feature value and SHAP contribution
        for pf in physics_positive_features:
            if pf in X_sub.columns and pd.api.types.is_numeric_dtype(X_sub[pf]):
                xv = X_sub[pf].fillna(X_sub[pf].median()).to_numpy(dtype=np.float64)
                yv = orig_sv[pf].to_numpy(dtype=np.float64)
                if np.std(xv) > 1e-8 and np.std(yv) > 1e-8:
                    corr = float(np.corrcoef(xv, yv)[0, 1])
                else:
                    corr = 0.0
                physics_checks.append(
                    {
                        "feature": pf,
                        "expected_direction": "positive (+)",
                        "shap_value_corr": round(corr, 3),
                        "agrees_with_physics": corr >= -0.05,
                    }
                )
    except Exception as exc:
        shap_summary.append({"error": str(exc)})

    return {
        "top_shap_features": shap_summary[:12],
        "top_permutation_features": perm_df.head(10).to_dict(orient="records"),
        "physics_sanity_checks": physics_checks,
    }


def _cli_main() -> None:
    import json
    from ml.config import load_ml_config, resolve_path

    cfg = load_ml_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    summary_path = reports_dir / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run `python -m ml.models.train --trials 50` first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    out = {}
    for task, row in summary.items():
        if not isinstance(row, dict):
            continue
        task_report = reports_dir / task / "REPORT.md"
        plots = sorted([p.name for p in (reports_dir / task).glob("shap_*.png")])
        out[task] = {
            "best_model": row.get("best_model"),
            "shap_plots": plots,
            "report_exists": task_report.exists(),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _cli_main()
