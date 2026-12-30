from __future__ import annotations

import math
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point

from ml.config import load_ml_config, resolve_path
from ml.features.hydrology import HYDRO_FEATURE_COLS, sample_hydrology_for_points
from ml.features.landcover import LANDCOVER_SOIL_COLS, sample_landcover_soil_for_points
from ml.features.terrain import TERRAIN_FEATURE_COLS, sample_terrain_for_points

# Strictly safe static susceptibility feature list (NO coordinates lat/lng, NO district_id, NO source_agreement)
SUSCEPTIBILITY_NUMERIC_FEATURES = (
    TERRAIN_FEATURE_COLS
    + HYDRO_FEATURE_COLS
    + LANDCOVER_SOIL_COLS
    + [
        "clim_mean_annual_rain_mm",
        "clim_mean_jjas_rain_mm",
        "clim_p95_daily_rain_mm",
    ]
)
SUSCEPTIBILITY_CATEGORICAL_FEATURES = ["region_group"]
SUSCEPTIBILITY_ALL_FEATURES = SUSCEPTIBILITY_NUMERIC_FEATURES + SUSCEPTIBILITY_CATEGORICAL_FEATURES


def _compute_spatial_block_id(lat: float, lng: float, region_group: str, block_km: float = 10.0) -> str:
    step_deg = block_km / 111.0
    by = math.floor(lat / step_deg)
    bx = math.floor(lng / step_deg)
    return f"{region_group}_{by}_{bx}"


def _sample_negatives_stratified(
    districts_gdf: gpd.GeoDataFrame,
    pos_df: pd.DataFrame,
    ratio: int,
    buffer_m: float,
    seed: int,
) -> pd.DataFrame:
    """
    Sample negative points inside districts that contain landslides, strictly >= buffer_m
    away from every positive landslide point in that district.
    """
    rng = np.random.default_rng(seed)
    buf_deg = buffer_m / 111000.0
    neg_rows: list[dict[str, Any]] = []

    counts_by_did = pos_df["district_id"].value_counts().to_dict()
    for _, d in districts_gdf.iterrows():
        did = d["district_id"]
        n_pos = counts_by_did.get(did, 0)
        if n_pos == 0:
            continue
        target_neg = n_pos * ratio
        geom = d["geometry"]
        minx, miny, maxx, maxy = float(d["min_lng"]), float(d["min_lat"]), float(d["max_lng"]), float(d["max_lat"])
        d_pos = pos_df[pos_df["district_id"] == did][["latitude", "longitude"]].to_numpy(dtype=np.float64)
        pos_tree = cKDTree(d_pos) if len(d_pos) > 0 else None

        collected = 0
        attempts = 0
        max_attempts = max(400, target_neg * 40)
        while collected < target_neg and attempts < max_attempts:
            batch = min(200, max_attempts - attempts)
            attempts += batch
            c_lng = rng.uniform(minx, maxx, size=batch)
            c_lat = rng.uniform(miny, maxy, size=batch)
            for la, lo in zip(c_lat, c_lng):
                if collected >= target_neg:
                    break
                if pos_tree is not None:
                    d_deg, _ = pos_tree.query([la, lo], k=1)
                    if d_deg < buf_deg:
                        continue
                if not geom.contains(Point(lo, la)):
                    continue
                collected += 1
                neg_rows.append(
                    {
                        "sample_id": f"neg-{did}-r{ratio}-{collected}",
                        "label": 0,
                        "district_id": did,
                        "district": d["district"],
                        "state": d["state"],
                        "region_group": d["region_group"],
                        "is_focus": bool(d["is_focus"]),
                        "latitude": round(float(la), 6),
                        "longitude": round(float(lo), 6),
                        "event_date": None,
                        "location_accuracy_km": 0.1,
                        "sample_weight": 1.0,
                        "source": "Stratified Spatial Negative Sample (buffer >= 750m)",
                        "download_date": d["download_date"],
                    }
                )
    return pd.DataFrame(neg_rows)


def build_focus_prediction_grid(grid_spacing_m: int = 250) -> pd.DataFrame:
    """Build uniform spatial prediction grid over the 4 focus districts for Task A mapping."""
    cfg = load_ml_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    rain_df = pd.read_parquet(interim_dir / "rainfall_daily.parquet")

    # Long-term climatology (using training pre-test period <= 2018-12-31 for leak-free scoring!)
    rain_pre = rain_df[rain_df["date"] <= "2018-12-31"].copy()
    from ml.features.history import fit_rainfall_climatology
    clim_df = fit_rainfall_climatology(rain_pre)

    step_lat = grid_spacing_m / 110574.0
    rows: list[dict[str, Any]] = []
    for _, d in districts_gdf[districts_gdf["is_focus"]].iterrows():
        geom = d["geometry"]
        minx, miny, maxx, maxy = float(d["min_lng"]), float(d["min_lat"]), float(d["max_lng"]), float(d["max_lat"])
        step_lng = grid_spacing_m / (111320.0 * math.cos(math.radians(float(d["centroid_lat"]))))
        lats = np.arange(miny, maxy, step_lat)
        lngs = np.arange(minx, maxx, step_lng)
        gx, gy = np.meshgrid(lngs, lats)
        flat_lng = gx.ravel()
        flat_lat = gy.ravel()
        inside_mask = shapely.contains_xy(geom, flat_lng, flat_lat)
        for lo, la in zip(flat_lng[inside_mask], flat_lat[inside_mask]):
            rows.append(
                {
                    "cell_id": f"grid-{d['district_id']}-{len(rows)}",
                    "district_id": d["district_id"],
                    "district": d["district"],
                    "state": d["state"],
                    "region_group": d["region_group"],
                    "is_focus": True,
                    "latitude": round(float(la), 5),
                    "longitude": round(float(lo), 5),
                }
            )

    grid_df = pd.DataFrame(rows)
    print(f"[Susceptibility Grid] Extracting static features for {len(grid_df)} cells ({grid_spacing_m}m) across 4 focus districts...", flush=True)
    terr = sample_terrain_for_points(grid_df)
    hydro = sample_hydrology_for_points(grid_df)
    lcs = sample_landcover_soil_for_points(grid_df)
    full = pd.concat([grid_df, terr, hydro, lcs], axis=1)
    full = full.merge(clim_df, on="district_id", how="left")
    full.to_parquet(processed_dir / "focus_susceptibility_grid.parquet", index=False)
    print(f"[Susceptibility Grid] Saved {len(full)} cells -> ml/data/processed/focus_susceptibility_grid.parquet")
    return full


def run_build_landslide_susceptibility() -> dict[str, Any]:
    cfg = load_ml_config()
    seed = int(cfg["seed"])
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    ls_df = pd.read_parquet(processed_dir / "landslide_events_clean.parquet")
    rain_df = pd.read_parquet(interim_dir / "rainfall_daily.parquet")

    # Training climatology baseline (computed strictly on pre-test years <= 2018-12-31)
    from ml.features.history import fit_rainfall_climatology
    clim_df = fit_rainfall_climatology(rain_df[rain_df["date"] <= "2018-12-31"])

    pos_rows: list[dict[str, Any]] = []
    for idx, r in ls_df.iterrows():
        acc = float(r.get("location_accuracy_km") or 10.0)
        # Weight down imprecise (> 5 km) points; keep all cleanly tagged
        w = 1.0 if acc <= 1.0 else (0.75 if acc <= 5.0 else 0.35)
        pos_rows.append(
            {
                "sample_id": f"pos-{r['raw_id']}-{idx}",
                "label": 1,
                "district_id": r["district_id"],
                "district": r["district"],
                "state": r["state"],
                "region_group": r["region_group"],
                "is_focus": bool(r["is_focus"]),
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "event_date": str(r["event_date"]),
                "location_accuracy_km": acc,
                "sample_weight": w,
                "source": str(r["source"]),
                "download_date": str(r["download_date"]),
            }
        )
    pos_df = pd.DataFrame(pos_rows)

    # Extract static features ONCE for positives, and sample 1:10 negatives and slice 1:1 / 1:5 / 1:10 subsets cleanly
    max_ratio = max(cfg["spatial"]["susceptibility_ratios"])
    neg_all = _sample_negatives_stratified(
        districts_gdf,
        pos_df,
        ratio=max_ratio,
        buffer_m=float(cfg["spatial"]["negative_buffer_m"]),
        seed=seed,
    )
    combined = pd.concat([pos_df, neg_all], ignore_index=True)

    print(f"[Susceptibility] Extracting DEM/Hydrology/WorldCover/Soil features for {len(combined)} samples ({len(pos_df)} pos + {len(neg_all)} neg)...", flush=True)
    terr = sample_terrain_for_points(combined)
    hydro = sample_hydrology_for_points(combined)
    lcs = sample_landcover_soil_for_points(combined)
    full = pd.concat([combined, terr, hydro, lcs], axis=1)
    full = full.merge(clim_df, on="district_id", how="left")

    full["spatial_block_id"] = [
        _compute_spatial_block_id(float(la), float(lo), str(rg), float(cfg["spatial"]["spatial_block_km"]))
        for la, lo, rg in zip(full["latitude"], full["longitude"], full["region_group"])
    ]
    full.to_parquet(processed_dir / "landslide_susceptibility_dataset.parquet", index=False)

    # Build focus grid (250m) for mapping & Task B OOF aggregation
    grid_df = build_focus_prediction_grid(int(cfg["spatial"]["susceptibility_grid_m"]))

    return {
        "positives": int((full["label"] == 1).sum()),
        "negatives_max_pool": int((full["label"] == 0).sum()),
        "focus_grid_cells": len(grid_df),
    }


if __name__ == "__main__":
    print(run_build_landslide_susceptibility())
