from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from ml.config import load_ml_config, resolve_path
from ml.features.rainfall import compute_strict_causal_rainfall_features


def run_build_flood_nowcast() -> dict[str, Any]:
    cfg = load_ml_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    rain_raw = pd.read_parquet(interim_dir / "rainfall_daily.parquet")
    floods_df = pd.read_parquet(processed_dir / "flood_events_clean.parquet")
    dfsi_df = pd.read_parquet(interim_dir / "district_flood_indices.parquet")
    terr_summary = pd.read_parquet(processed_dir / "district_terrain_summary.parquet")
    rivers_gdf = gpd.read_parquet(interim_dir / "osm_rivers.parquet")

    # Static river length density per district (strictly spatial physical metric, zero future leakage)
    river_density_rows: list[dict[str, Any]] = []
    for _, d in districts_gdf.iterrows():
        did = d["district_id"]
        area = max(1.0, float(d["area_sq_km"]))
        geom = d["geometry"]
        cnt = int(rivers_gdf.geometry.intersects(geom).sum()) if len(rivers_gdf) > 0 else 0
        river_density_rows.append({"district_id": did, "dist_river_segments_per_100km2": round((cnt / area) * 100.0, 2)})
    river_dens_df = pd.DataFrame(river_density_rows)

    # Strict causal weather features across full timeline before filtering months
    rain_feat = compute_strict_causal_rainfall_features(rain_raw)
    rain_feat["date_dt"] = pd.to_datetime(rain_feat["date"])
    rain_feat["year"] = rain_feat["date_dt"].dt.year
    rain_feat["month"] = rain_feat["date_dt"].dt.month

    # IITD IFI v3 covers up to 2023 reliably -> cap flood nowcast panel at 2023 so 2024 missing labels aren't treated as negatives!
    max_flood_year = min(int(cfg["dates"]["nowcast_end_year"]), int(floods_df["year"].max()) if len(floods_df) else 2023)
    monsoon_months = set(cfg["dates"]["monsoon_months"])
    df = rain_feat[
        (rain_feat["month"].isin(monsoon_months))
        & (rain_feat["year"] >= int(cfg["dates"]["nowcast_start_year"]))
        & (rain_feat["year"] <= max_flood_year)
    ].copy().reset_index(drop=True)

    # Expand active flood intervals [start_date .. end_date] & onset date per district
    active_days: dict[tuple[str, str], str] = {}
    onset_days: set[tuple[str, str]] = set()
    for _, f in floods_df[floods_df["year"] >= int(cfg["dates"]["nowcast_start_year"])].iterrows():
        did = str(f["district_id"])
        s_dt = pd.to_datetime(f["start_date"])
        e_dt = pd.to_datetime(f["end_date"])
        eid = str(f["event_id"])
        onset_days.add((did, s_dt.strftime("%Y-%m-%d")))
        for cur in pd.date_range(s_dt, e_dt, freq="D"):
            active_days[(did, cur.strftime("%Y-%m-%d"))] = eid

    df["y_flood_active"] = [
        1 if (str(did), str(dt)) in active_days else 0
        for did, dt in zip(df["district_id"], df["date"])
    ]
    df["y_flood_onset_0"] = [
        1 if (str(did), str(dt)) in onset_days else 0
        for did, dt in zip(df["district_id"], df["date"])
    ]

    # Onset within next 1-3 days (t, t+1, or t+2)
    df = df.sort_values(["district_id", "date_dt"]).reset_index(drop=True)
    o1 = df.groupby("district_id")["y_flood_onset_0"].shift(-1).fillna(0).astype(int)
    o2 = df.groupby("district_id")["y_flood_onset_0"].shift(-2).fillna(0).astype(int)
    df["y_flood_onset_3d"] = np.clip(df["y_flood_onset_0"] + o1 + o2, 0, 1)

    # Group multi-day flood spells so one event never spans train and validation
    df["event_group_id"] = [
        active_days.get((str(did), str(dt)), f"{did}_{yr}_m{mo}")
        for did, dt, yr, mo in zip(df["district_id"], df["date"], df["year"], df["month"])
    ]

    df = df.merge(terr_summary, on="district_id", how="left")
    df = df.merge(dfsi_df[["district_id", "dfsi_score", "ifi_impact_events", "ifi_flooded_area_pct"]], on="district_id", how="left")
    df = df.merge(river_dens_df, on="district_id", how="left")
    df = df.drop(columns=["date_dt"])

    df.to_parquet(processed_dir / "flood_nowcast_dataset.parquet", index=False)
    print(
        f"[FloodNowcast] Built {len(df)} monsoon district-days (2007-{max_flood_year}): "
        f"active_flood_days={int(df['y_flood_active'].sum())} (focus={int(df[df['is_focus']]['y_flood_active'].sum())}), "
        f"onset_3d_days={int(df['y_flood_onset_3d'].sum())}"
    )
    return {
        "rows": len(df),
        "max_year": max_flood_year,
        "active_positives": int(df["y_flood_active"].sum()),
        "onset_3d_positives": int(df["y_flood_onset_3d"].sum()),
        "focus_active_positives": int(df[df["is_focus"]]["y_flood_active"].sum()),
    }


if __name__ == "__main__":
    print(run_build_flood_nowcast())
