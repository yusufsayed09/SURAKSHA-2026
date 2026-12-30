from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from ml.config import load_ml_config, resolve_path
from ml.features.rainfall import DYNAMIC_RAINFALL_FEATURE_COLS, compute_strict_causal_rainfall_features
from ml.features.terrain import load_dem_tile
from ml.ingest.terrain import _tile_name

import math
from shapely.geometry import Point


def _compute_district_terrain_summaries(districts_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Compute purely physical terrain summaries per district (mean_slope, p90_slope, mean_elev,
    mean_hand, low_lying_hand_lt5m_pct) from Copernicus DEM 90m tiles using zero label information.
    """
    cfg = load_ml_config()
    dem_dir = resolve_path(cfg["paths"]["raw_dir"]) / "dem90"
    rows: list[dict[str, Any]] = []

    tile_cache: dict[str, Any] = {}
    for _, d in districts_gdf.iterrows():
        did = d["district_id"]
        geom = d["geometry"]
        minx, miny, maxx, maxy = float(d["min_lng"]), float(d["min_lat"]), float(d["max_lng"]), float(d["max_lat"])
        # Sample ~150 evenly spaced points inside district polygon (deterministic ~2km sample grid)
        lats = np.linspace(miny, maxy, 16)
        lngs = np.linspace(minx, maxx, 16)
        pts = [(float(la), float(lo)) for la in lats for lo in lngs if geom.contains(Point(float(lo), float(la)))]
        if not pts:
            pts = [(float(d["centroid_lat"]), float(d["centroid_lng"]))]

        elevs, slopes, hands, rels = [], [], [], []
        for la, lo in pts:
            tag = _tile_name(math.floor(la), math.floor(lo))
            tpath = dem_dir / f"{tag}.tif"
            if not tpath.exists():
                continue
            if tag not in tile_cache:
                tile_cache[tag] = load_dem_tile(tpath)
            derivs, x0, y0, dlng, dlat, h, w = tile_cache[tag]
            c = min(w - 1, max(0, round((lo - x0) / dlng)))
            r = min(h - 1, max(0, round((y0 - la) / dlat)))
            elevs.append(float(derivs["elevation_m"][r, c]))
            slopes.append(float(derivs["slope_deg"][r, c]))
            hands.append(float(derivs["hand_m"][r, c]))
            rels.append(float(derivs["relative_relief"][r, c]))

        rows.append(
            {
                "district_id": did,
                "dist_elev_mean_m": round(float(np.mean(elevs)), 1) if elevs else np.nan,
                "dist_slope_mean_deg": round(float(np.mean(slopes)), 2) if slopes else np.nan,
                "dist_slope_p90_deg": round(float(np.percentile(slopes, 90)), 2) if slopes else np.nan,
                "dist_hand_mean_m": round(float(np.mean(hands)), 2) if hands else np.nan,
                "dist_low_lying_hand_lt5m_pct": round(float(np.mean(np.array(hands) <= 5.0)) * 100.0, 2) if hands else np.nan,
                "dist_relief_mean_m": round(float(np.mean(rels)), 1) if rels else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_build_landslide_nowcast() -> dict[str, Any]:
    cfg = load_ml_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    rain_raw = pd.read_parquet(interim_dir / "rainfall_daily.parquet")
    ls_df = pd.read_parquet(processed_dir / "landslide_events_clean.parquet")

    # Save physical district terrain summaries (reused cleanly by Task B & Task C)
    terr_summary = _compute_district_terrain_summaries(districts_gdf)
    terr_summary.to_parquet(processed_dir / "district_terrain_summary.parquet", index=False)

    # Strict causal weather features across full timeline BEFORE filtering to monsoon months
    # so May 1 rolling 30d window uses April real weather!
    rain_feat = compute_strict_causal_rainfall_features(rain_raw)

    rain_feat["date_dt"] = pd.to_datetime(rain_feat["date"])
    rain_feat["year"] = rain_feat["date_dt"].dt.year
    rain_feat["month"] = rain_feat["date_dt"].dt.month

    monsoon_months = set(cfg["dates"]["monsoon_months"])
    df = rain_feat[
        (rain_feat["month"].isin(monsoon_months))
        & (rain_feat["year"] >= int(cfg["dates"]["nowcast_start_year"]))
        & (rain_feat["year"] <= int(cfg["dates"]["nowcast_end_year"]))
    ].copy().reset_index(drop=True)

    # Positive day lookup: exact day t landslide in district_id
    ls_pos_set = set(zip(ls_df["district_id"].astype(str), ls_df["event_date"].astype(str)))
    df["y_landslide"] = [
        1 if (str(did), str(dt)) in ls_pos_set else 0
        for did, dt in zip(df["district_id"], df["date"])
    ]

    # Window variant: landslide today (t) OR tomorrow (t+1)
    df = df.sort_values(["district_id", "date_dt"]).reset_index(drop=True)
    y_next = df.groupby("district_id")["y_landslide"].shift(-1).fillna(0).astype(int)
    df["y_landslide_0_1"] = np.maximum(df["y_landslide"], y_next)

    # Episode event_group_id so consecutive/nearby event days never straddle train & validation splits
    df["event_group_id"] = df["district_id"] + "_" + df["year"].astype(str) + "_m" + df["month"].astype(str)
    df = df.merge(terr_summary, on="district_id", how="left")
    df = df.drop(columns=["date_dt"])

    df.to_parquet(processed_dir / "landslide_nowcast_dataset.parquet", index=False)
    print(
        f"[LandslideNowcast] Built {len(df)} monsoon district-days "
        f"(positives={int(df['y_landslide'].sum())}, focus_positives={int(df[df['is_focus']]['y_landslide'].sum())})"
    )
    return {
        "rows": len(df),
        "positives": int(df["y_landslide"].sum()),
        "focus_positives": int(df[df["is_focus"]]["y_landslide"].sum()),
        "positive_rate": round(float(df["y_landslide"].mean()), 6),
    }


if __name__ == "__main__":
    print(run_build_landslide_nowcast())
