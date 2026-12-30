from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.config import settings
from app.models import District, PredictionLog, WeatherObservation
from ml.config import load_ml_config, resolve_path
from ml.features.history import compute_rain_anomaly_percentile
from ml.features.rainfall import compute_strict_causal_rainfall_features
from ml.ingest.common import normalize_district_token
from ml.models.explain import explain_single_prediction

SURAKSHA_ML_DISCLAIMER = (
    "ML decision-support estimate only, NOT an official warning. Always defer to IMD, NDMA, CWC, GSI, and SDMA alerts."
)
TASK_NAMES = ("landslide_susceptibility", "landslide_nowcast", "flood_nowcast", "flood_onset_3d")


class LoadedTaskBundle:
    def __init__(self, task_name: str, version: str, reg_dir: Path) -> None:
        self.task_name = task_name
        self.version = version
        self.reg_dir = reg_dir
        self.model = joblib.load(reg_dir / "model.joblib")
        self.schema = json.loads((reg_dir / "feature_schema.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((reg_dir / "thresholds.json").read_text(encoding="utf-8"))
        self.metrics = json.loads((reg_dir / "metrics.json").read_text(encoding="utf-8"))
        self.feature_names = [f["name"] for f in self.schema["features"]]
        self.schema_by_name = {f["name"]: f for f in self.schema["features"]}

    def classify_probability(self, p: float) -> str:
        crit = float(self.thresholds.get("critical_threshold", 0.70))
        high = float(self.thresholds.get("high_threshold", 0.50))
        mod = float(self.thresholds.get("moderate_threshold", 0.25))
        if p >= crit:
            return "critical"
        if p >= high:
            return "high"
        if p >= mod:
            return "moderate"
        return "low"

    def validate_and_align(self, records: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[list[str]], bool]:
        aligned_rows: list[dict[str, Any]] = []
        ood_per_row: list[list[str]] = []
        inputs_complete = True

        for rec in records:
            row: dict[str, Any] = {}
            ood_feats: list[str] = []
            for fspec in self.schema["features"]:
                fname = fspec["name"]
                val = rec.get(fname)
                if fspec["dtype"] == "float":
                    if val is None or (isinstance(val, float) and not math.isfinite(val)):
                        inputs_complete = False
                        row[fname] = float(fspec.get("train_median", 0.0))
                    else:
                        fval = float(val)
                        if not math.isfinite(fval) or abs(fval) > 1e7:
                            raise ValueError(f"Out-of-physical-range value for '{fname}': {val}")
                        tmin = fspec.get("train_min")
                        tmax = fspec.get("train_max")
                        if tmin is not None and tmax is not None and (fval < tmin or fval > tmax):
                            ood_feats.append(fname)
                        row[fname] = fval
                else:
                    sval = str(val) if val is not None else str(fspec.get("default_value", "western_ghats"))
                    allowed = set(fspec.get("allowed_values", []))
                    if allowed and sval not in allowed:
                        ood_feats.append(fname)
                    row[fname] = sval
            aligned_rows.append(row)
            ood_per_row.append(ood_feats)

        return pd.DataFrame(aligned_rows, columns=self.feature_names), ood_per_row, inputs_complete


class MLInferenceService:
    """Lazy singleton manager for versioned SURAKSHA ML models and shared training feature builders."""

    def __init__(self) -> None:
        self._bundles: dict[str, LoadedTaskBundle] = {}
        self._loaded = False
        self._susceptibility_geojson: dict[str, Any] | None = None
        self._rain_hist_df: pd.DataFrame | None = None
        self._rain_train_ref_df: pd.DataFrame | None = None
        self._terrain_summary_map: dict[str, dict[str, Any]] | None = None
        self._dfsi_map: dict[str, dict[str, Any]] | None = None
        self._oof_susc_map: dict[str, dict[str, Any]] | None = None
        self._river_dens_map: dict[str, float] | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        cfg = load_ml_config()
        reg_root = resolve_path(cfg["paths"]["registry_dir"])
        req_version = getattr(settings, "model_version", None) or cfg.get("model_version", "v1.0.0")

        for task in TASK_NAMES:
            task_root = reg_root / task
            if not task_root.exists():
                continue
            ver = req_version
            if ver == "LATEST" or not (task_root / ver / "model.joblib").exists():
                latest_file = task_root / "LATEST"
                if latest_file.exists():
                    ver = latest_file.read_text(encoding="utf-8").strip()
            bundle_dir = task_root / ver
            if (bundle_dir / "model.joblib").exists():
                try:
                    self._bundles[task] = LoadedTaskBundle(task, ver, bundle_dir)
                except Exception as exc:
                    print(f"[MLService] Failed loading bundle {task}/{ver}: {exc}")

        self._loaded = True

    def _ensure_static_lookups(self) -> None:
        cfg = load_ml_config()
        interim_dir = resolve_path(cfg["paths"]["interim_dir"])
        processed_dir = resolve_path(cfg["paths"]["processed_dir"])

        if self._terrain_summary_map is None:
            p = processed_dir / "district_terrain_summary.parquet"
            if p.exists():
                tdf = pd.read_parquet(p)
                self._terrain_summary_map = tdf.set_index("district_id").to_dict(orient="index")
            else:
                self._terrain_summary_map = {}

        if self._dfsi_map is None:
            p = interim_dir / "district_flood_indices.parquet"
            if p.exists():
                ddf = pd.read_parquet(p)
                self._dfsi_map = ddf.set_index("district_id").to_dict(orient="index")
            else:
                self._dfsi_map = {}

        if self._oof_susc_map is None:
            p = processed_dir / "oof_district_susceptibility.json"
            self._oof_susc_map = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

        if self._rain_hist_df is None:
            p = interim_dir / "rainfall_daily.parquet"
            if p.exists():
                rdf = pd.read_parquet(p)
                self._rain_hist_df = rdf
                tr_sub = rdf[rdf["date"] < cfg["dates"]["temporal_test_start"]].copy()
                if "rain_3d" not in tr_sub.columns:
                    tr_sub = compute_strict_causal_rainfall_features(tr_sub)
                self._rain_train_ref_df = tr_sub
            else:
                self._rain_hist_df = pd.DataFrame()
                self._rain_train_ref_df = pd.DataFrame()

        if self._river_dens_map is None:
            fn = processed_dir / "flood_nowcast_dataset.parquet"
            if fn.exists():
                fdf = pd.read_parquet(fn, columns=["district_id", "dist_river_segments_per_100km2"]).drop_duplicates("district_id")
                self._river_dens_map = dict(zip(fdf["district_id"], fdf["dist_river_segments_per_100km2"]))
            else:
                self._river_dens_map = {}

    def loaded_versions(self) -> dict[str, str]:
        self._ensure_loaded()
        return {k: b.version for k, b in self._bundles.items()}

    def get_bundle(self, task_name: str) -> LoadedTaskBundle | None:
        self._ensure_loaded()
        return self._bundles.get(task_name)

    def get_models_summary(self) -> dict[str, Any]:
        self._ensure_loaded()
        models_info = []
        for task, b in self._bundles.items():
            models_info.append(
                {
                    "task": task,
                    "version": b.version,
                    "best_model": b.metrics.get("best_model"),
                    "training_date": b.metrics.get("training_date"),
                    "cv_pr_auc": b.metrics.get("cv_pr_auc"),
                    "test_metrics": b.metrics.get("test_metrics"),
                    "thresholds": b.thresholds,
                    "onnx_exported": bool((b.metrics.get("onnx_export") or {}).get("exported")),
                }
            )
        return {
            "risk_engine_mode": settings.risk_engine,
            "loaded_count": len(models_info),
            "models": models_info,
            "limitations": [
                "Landslide catalogs (NASA COOLR / GSI) under-report remote hillslopes and have varying spatial precision.",
                "Flood inventory (IITD IFI v3) records are district-level rather than village polygons.",
                "Reanalysis & live NWP rainfall (~10 km grid) smooths isolated cloudburst peaks.",
                SURAKSHA_ML_DISCLAIMER,
            ],
        }

    def get_susceptibility_geojson(
        self,
        *,
        district: str | None = None,
        bbox: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        bundle = self.get_bundle("landslide_susceptibility")
        if not bundle:
            return {"type": "FeatureCollection", "metadata": {"status": "model_not_loaded"}, "features": []}

        if self._susceptibility_geojson is None:
            gj_path = bundle.reg_dir / "susceptibility_map.geojson"
            if gj_path.exists():
                self._susceptibility_geojson = json.loads(gj_path.read_text(encoding="utf-8"))
            else:
                self._susceptibility_geojson = {"type": "FeatureCollection", "features": []}

        feats = self._susceptibility_geojson.get("features", [])
        if district and district.lower() not in ("all", "all india"):
            norm = normalize_district_token(district)
            target_did = norm["district_id"] if norm else district.lower()
            feats = [
                f
                for f in feats
                if f["properties"].get("district_id") == target_did
                or f["properties"].get("district", "").lower() == district.lower()
            ]
        if bbox:
            try:
                min_lng, min_lat, max_lng, max_lat = [float(x) for x in bbox.split(",")]
                feats = [
                    f
                    for f in feats
                    if min_lng <= f["geometry"]["coordinates"][0] <= max_lng
                    and min_lat <= f["geometry"]["coordinates"][1] <= max_lat
                ]
            except ValueError:
                pass

        return {
            "type": "FeatureCollection",
            "metadata": {
                "model_version": bundle.version,
                "best_model": bundle.metrics.get("best_model"),
                "count": len(feats),
                "disclaimer": SURAKSHA_ML_DISCLAIMER,
            },
            "features": feats,
        }

    def _fetch_live_trailing_weather(self, lat: float, lng: float, target_dt: date, horizon: int) -> pd.DataFrame:
        """Fetch live Open-Meteo past 31 days + 3-day forecast for dynamic nowcast inference."""
        try:
            with httpx.Client(follow_redirects=True, timeout=15.0) as client:
                r = client.get(
                    settings.open_meteo_forecast_url,
                    params={
                        "latitude": round(lat, 4),
                        "longitude": round(lng, 4),
                        "daily": "precipitation_sum,rain_sum,precipitation_hours,temperature_2m_max,et0_fao_evapotranspiration",
                        "past_days": 32,
                        "forecast_days": 4,
                        "timezone": "Asia/Kolkata",
                    },
                )
                r.raise_for_status()
                daily = r.json().get("daily") or {}
                times = daily.get("time") or []
                p_sum = daily.get("precipitation_sum") or []
                et0 = daily.get("et0_fao_evapotranspiration") or []
                rows = [
                    {
                        "date": str(t)[:10],
                        "precip_mm": float(p) if p is not None else 0.0,
                        "et0_mm": float(e) if e is not None else 4.0,
                    }
                    for t, p, e in zip(times, p_sum, et0)
                ]
                return pd.DataFrame(rows)
        except Exception:
            return pd.DataFrame()

    def _build_dynamic_row(
        self,
        db: Session,
        district_obj: District | None,
        district_id: str,
        district_name: str,
        region_group: str,
        target_date_str: str,
        horizon: int = 1,
    ) -> tuple[dict[str, Any], bool, str]:
        self._ensure_static_lookups()
        target_dt = date.fromisoformat(target_date_str)
        # Forecast shift: if horizon > 1 (e.g. +2d or +3d forecast), anchor window up to target_dt + (horizon - 1) if forecast exists
        window_anchor = target_dt + timedelta(days=max(0, horizon - 1))
        anchor_str = window_anchor.isoformat()
        start_win_str = (window_anchor - timedelta(days=35)).isoformat()

        inputs_complete = True
        ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Assemble 35-day trailing daily weather series cleanly
        sub_hist = pd.DataFrame()
        if self._rain_hist_df is not None and len(self._rain_hist_df) > 0:
            # Prefer matching anchor window in historical archive if target_dt is historical (<= 2024-11-30)
            m = (
                (self._rain_hist_df["district_id"] == district_id)
                & (self._rain_hist_df["date"] >= start_win_str)
                & (self._rain_hist_df["date"] <= anchor_str)
            )
            sub_hist = self._rain_hist_df.loc[m, ["district_id", "date", "precip_mm", "et0_mm"]].copy()

        # Check if we need live Open-Meteo Forecast/Past series (e.g., today / future forecast / post-archive date)
        if len(sub_hist) < 25 and district_obj is not None:
            live_df = self._fetch_live_trailing_weather(district_obj.centroid_lat, district_obj.centroid_lng, target_dt, horizon)
            if len(live_df) > 0:
                live_df["district_id"] = district_id
                sub_hist = live_df[live_df["date"] <= anchor_str].copy()
            else:
                # Fallback to WeatherObservation DB snapshot if offline/sandboxed
                obs = db.get(WeatherObservation, district_id)
                if obs and obs.nasa_power_daily_json:
                    rows = [
                        {"district_id": district_id, "date": item["date"], "precip_mm": float(item["rainfall_mm"]), "et0_mm": 4.0}
                        for item in obs.nasa_power_daily_json
                    ]
                    if obs.daily_json:
                        for item in obs.daily_json:
                            rows.append(
                                {
                                    "district_id": district_id,
                                    "date": item["date"],
                                    "precip_mm": float(item.get("precipitation_sum_mm") or 0.0),
                                    "et0_mm": 4.0,
                                }
                            )
                    sub_hist = pd.DataFrame(rows).drop_duplicates("date")
                    ts_now = obs.fetched_at
                else:
                    inputs_complete = False

        if len(sub_hist) == 0:
            inputs_complete = False
            # Construct minimal empty 5-day series so fallback triggers honestly
            sub_hist = pd.DataFrame(
                [
                    {
                        "district_id": district_id,
                        "date": (window_anchor - timedelta(days=i)).isoformat(),
                        "precip_mm": float(district_obj.rain_24h_mm or 0.0) if (i == 1 and district_obj) else 0.0,
                        "et0_mm": 4.0,
                    }
                    for i in range(4, -1, -1)
                ]
            )

        # Ensure anchor row exists in sub_hist so compute_strict_causal_rainfall_features emits shift(1) up to anchor-1
        if anchor_str not in set(sub_hist["date"]):
            sub_hist = pd.concat(
                [
                    sub_hist,
                    pd.DataFrame([{"district_id": district_id, "date": anchor_str, "precip_mm": 0.0, "et0_mm": 4.0}]),
                ],
                ignore_index=True,
            )

        # Include upstream donor districts from rainfall_daily.parquet if historical date
        feat_input = sub_hist.copy()
        feat_df = compute_strict_causal_rainfall_features(feat_input)
        target_row = feat_df[feat_df["date"] == anchor_str].iloc[-1].to_dict()

        if self._rain_train_ref_df is not None and len(self._rain_train_ref_df) > 0:
            pct = compute_rain_anomaly_percentile(pd.DataFrame([target_row]), self._rain_train_ref_df)
            target_row["rain_3d_percentile_train"] = float(pct.iloc[0])
        else:
            target_row["rain_3d_percentile_train"] = 0.5

        # Merge static terrain, OOF susceptibility, DFSI, river density
        terr = (self._terrain_summary_map or {}).get(district_id, {})
        dfsi = (self._dfsi_map or {}).get(district_id, {})
        susc = (self._oof_susc_map or {}).get(district_id, {})
        riv_d = (self._river_dens_map or {}).get(district_id, 5.0)

        target_row.update(
            {
                "region_group": region_group,
                "susc_oof_mean": float(susc.get("susc_oof_mean", 0.25)),
                "susc_oof_p90": float(susc.get("susc_oof_p90", 0.45)),
                "susc_oof_max": float(susc.get("susc_oof_max", 0.65)),
                "dist_elev_mean_m": float(terr.get("dist_elev_mean_m", 500.0)),
                "dist_slope_mean_deg": float(terr.get("dist_slope_mean_deg", 10.0)),
                "dist_slope_p90_deg": float(terr.get("dist_slope_p90_deg", 22.0)),
                "dist_hand_mean_m": float(terr.get("dist_hand_mean_m", 18.0)),
                "dist_low_lying_hand_lt5m_pct": float(terr.get("dist_low_lying_hand_lt5m_pct", 25.0)),
                "dist_relief_mean_m": float(terr.get("dist_relief_mean_m", 120.0)),
                "dist_river_segments_per_100km2": float(riv_d),
                "dfsi_score": float(dfsi.get("dfsi_score", 2.0)),
                "ifi_flooded_area_pct": float(dfsi.get("ifi_flooded_area_pct", 5.0)),
            }
        )
        return target_row, inputs_complete, ts_now

    def _log_prediction(
        self,
        db: Session,
        *,
        task: str,
        model_version: str,
        district_id: str,
        target_date: str,
        probability: float,
        risk_level: str,
        inputs: dict[str, Any],
        ood_flag: bool,
    ) -> None:
        try:
            db.add(
                PredictionLog(
                    task=task,
                    model_version=model_version,
                    district_id=district_id,
                    target_date=target_date,
                    probability=round(float(probability), 5),
                    risk_level=risk_level,
                    inputs_json=inputs,
                    ood_flag=ood_flag,
                    created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                )
            )
            db.commit()
        except Exception:
            db.rollback()

    def predict_nowcast(
        self,
        db: Session,
        *,
        district_query: str,
        hazard: str,
        target_date: str | None = None,
        horizon: int = 1,
    ) -> dict[str, Any]:
        task_name = (
            "landslide_nowcast"
            if hazard == "landslide"
            else ("flood_onset_3d" if horizon > 1 else "flood_nowcast")
        )
        bundle = self.get_bundle(task_name)
        if bundle is None and task_name == "flood_onset_3d":
            bundle = self.get_bundle("flood_nowcast")

        norm = normalize_district_token(district_query)
        did = norm["district_id"] if norm else district_query
        dname = norm["district_name"] if norm else district_query
        rgroup = norm["region_group"] if norm else "western_ghats"
        dist_obj = db.get(District, did) or db.query(District).filter(District.name.ilike(dname)).first()

        dt_str = target_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        row_dict, inputs_complete, ts_now = self._build_dynamic_row(
            db, dist_obj, did, dname, rgroup, dt_str, horizon=horizon
        )

        if bundle is None:
            # Honest fallback to rule score when model registry artifacts are missing
            from ml.models.baselines import rule_based_risk_score_dynamic
            p_rule = float(rule_based_risk_score_dynamic(pd.DataFrame([row_dict]), hazard=hazard)[0])
            r_level = "critical" if p_rule >= 0.8 else ("high" if p_rule >= 0.65 else ("moderate" if p_rule >= 0.4 else "low"))
            return {
                "district": dname,
                "district_id": did,
                "date": dt_str,
                "hazard": hazard,
                "horizon_days": horizon,
                "probability": round(p_rule, 4),
                "risk_level": r_level,
                "threshold": 0.65,
                "top_factors": [
                    {
                        "feature": "rain_3d",
                        "value": round(float(row_dict.get("rain_3d", 0.0)), 1),
                        "unit": "mm",
                        "contribution": round(p_rule, 3),
                        "text": f"Rule fallback (model artifact unavailable) · 72h rain {row_dict.get('rain_3d', 0.0):.1f} mm",
                    }
                ],
                "model_version": "rules_fallback",
                "data_timestamp": ts_now,
                "inputs_complete": False,
                "out_of_distribution": False,
                "ood_features": [],
                "engine_used": "rules_fallback",
                "disclaimer": SURAKSHA_ML_DISCLAIMER,
            }

        X_df, ood_lists, schema_complete = bundle.validate_and_align([row_dict])
        prob = float(bundle.model.predict_proba(X_df)[:, 1][0])
        r_level = bundle.classify_probability(prob)
        thr = float(bundle.thresholds.get("operating_threshold", 0.5))
        factors = explain_single_prediction(bundle.model, X_df, bundle.feature_names, top_k=3)
        ood_feats = ood_lists[0]

        self._log_prediction(
            db,
            task=task_name,
            model_version=bundle.version,
            district_id=did,
            target_date=dt_str,
            probability=prob,
            risk_level=r_level,
            inputs={k: row_dict.get(k) for k in bundle.feature_names},
            ood_flag=bool(ood_feats),
        )

        return {
            "district": dname,
            "district_id": did,
            "date": dt_str,
            "hazard": hazard,
            "horizon_days": horizon,
            "probability": round(prob, 4),
            "risk_level": r_level,
            "threshold": thr,
            "top_factors": factors,
            "model_version": bundle.version,
            "data_timestamp": ts_now,
            "inputs_complete": bool(inputs_complete and schema_complete),
            "out_of_distribution": bool(ood_feats),
            "ood_features": ood_feats,
            "engine_used": f"ml ({bundle.metrics.get('best_model')})",
            "disclaimer": SURAKSHA_ML_DISCLAIMER,
        }

    def predict_batch(self, task_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        bundle = self.get_bundle(task_name)
        if bundle is None:
            raise RuntimeError(f"Model bundle for task '{task_name}' is not loaded in registry.")

        X_df, ood_lists, _ = bundle.validate_and_align(records)
        probs = bundle.model.predict_proba(X_df)[:, 1]
        thr = float(bundle.thresholds.get("operating_threshold", 0.5))

        items = []
        for idx, (p, ood_f) in enumerate(zip(probs, ood_lists)):
            prob = float(p)
            factors = explain_single_prediction(bundle.model, X_df.iloc[[idx]], bundle.feature_names, top_k=3)
            items.append(
                {
                    "index": idx,
                    "probability": round(prob, 4),
                    "risk_level": bundle.classify_probability(prob),
                    "threshold": thr,
                    "top_factors": factors,
                    "out_of_distribution": bool(ood_f),
                    "ood_features": ood_f,
                }
            )

        return {
            "task": task_name,
            "model_version": bundle.version,
            "count": len(items),
            "predictions": items,
            "disclaimer": SURAKSHA_ML_DISCLAIMER,
        }


@lru_cache(maxsize=1)
def get_ml_service() -> MLInferenceService:
    return MLInferenceService()
