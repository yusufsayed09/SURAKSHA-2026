from __future__ import annotations

import math
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ml.config import load_ml_config, resolve_path

HYDRO_FEATURE_COLS = [
    "dist_to_river_km",
    "dist_to_road_km",
    "river_density_5km_pts",
    "road_density_5km_pts",
    "nearest_stream_order",
]


def _sample_geom_vertices(gdf: gpd.GeoDataFrame, max_step_deg: float = 0.0025) -> tuple[np.ndarray, np.ndarray]:
    """Flatten LineStrings/MultiLineStrings into dense vertex arrays (lat, lng) + attribute order."""
    coords: list[tuple[float, float]] = []
    attrs: list[int] = []
    has_order = "stream_order_proxy" in gdf.columns

    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        order_val = int(row["stream_order_proxy"]) if has_order else 1
        geoms = getattr(geom, "geoms", [geom])
        for g in geoms:
            line_coords = list(g.coords)
            for i in range(len(line_coords) - 1):
                x1, y1 = float(line_coords[i][0]), float(line_coords[i][1])
                x2, y2 = float(line_coords[i + 1][0]), float(line_coords[i + 1][1])
                dist_deg = math.hypot(x2 - x1, y2 - y1)
                steps = max(1, min(20, int(math.ceil(dist_deg / max_step_deg))))
                for s in range(steps + 1):
                    t = s / steps
                    coords.append((y1 + t * (y2 - y1), x1 + t * (x2 - x1)))
                    attrs.append(order_val)
    if not coords:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.int32)
    return np.asarray(coords, dtype=np.float64), np.asarray(attrs, dtype=np.int32)


def _to_local_xy_km(lats: np.ndarray, lngs: np.ndarray, ref_lat: float = 20.0) -> np.ndarray:
    """Fast local metric approximation (km) for cKDTree radius and nearest-neighbor distances."""
    kx = 111.320 * math.cos(math.radians(ref_lat))
    ky = 110.574
    return np.column_stack([lats * ky, lngs * kx])


def sample_hydrology_for_points(points_df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_ml_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    out = pd.DataFrame(index=points_df.index)
    for col in HYDRO_FEATURE_COLS:
        out[col] = np.nan

    if len(points_df) == 0:
        return out

    rivers_path = interim_dir / "osm_rivers.parquet"
    roads_path = interim_dir / "osm_roads.parquet"
    pts_lats = points_df["latitude"].to_numpy(dtype=np.float64)
    pts_lngs = points_df["longitude"].to_numpy(dtype=np.float64)

    # Evaluate separately in Western Ghats (ref ~14 N) & Himalayas (ref ~30 N) for minimal distortion
    is_himalaya = pts_lats > 24.0
    for mask, ref_lat in ((~is_himalaya, 14.0), (is_himalaya, 30.0)):
        if not mask.any():
            continue
        sub_idx = points_df.index[mask]
        q_xy = _to_local_xy_km(pts_lats[mask], pts_lngs[mask], ref_lat=ref_lat)

        if rivers_path.exists():
            rivers_gdf = gpd.read_parquet(rivers_path)
            if len(rivers_gdf) > 0:
                rv_pts, rv_orders = _sample_geom_vertices(rivers_gdf)
                rv_mask = (rv_pts[:, 0] > 24.0) if ref_lat > 24.0 else (rv_pts[:, 0] <= 24.0)
                if rv_mask.any():
                    rv_xy = _to_local_xy_km(rv_pts[rv_mask, 0], rv_pts[rv_mask, 1], ref_lat=ref_lat)
                    sub_orders = rv_orders[rv_mask]
                    tree = cKDTree(rv_xy)
                    dists, nearest_i = tree.query(q_xy, k=1, workers=-1)
                    dens = tree.query_ball_point(q_xy, r=5.0, return_length=True, workers=-1)
                    out.loc[sub_idx, "dist_to_river_km"] = np.round(dists, 3)
                    out.loc[sub_idx, "nearest_stream_order"] = sub_orders[nearest_i]
                    out.loc[sub_idx, "river_density_5km_pts"] = np.asarray(dens, dtype=np.float32)

        if roads_path.exists():
            roads_gdf = gpd.read_parquet(roads_path)
            if len(roads_gdf) > 0:
                rd_pts, _ = _sample_geom_vertices(roads_gdf)
                rd_mask = (rd_pts[:, 0] > 24.0) if ref_lat > 24.0 else (rd_pts[:, 0] <= 24.0)
                if rd_mask.any():
                    rd_xy = _to_local_xy_km(rd_pts[rd_mask, 0], rd_pts[rd_mask, 1], ref_lat=ref_lat)
                    tree = cKDTree(rd_xy)
                    dists, _ = tree.query(q_xy, k=1, workers=-1)
                    dens = tree.query_ball_point(q_xy, r=5.0, return_length=True, workers=-1)
                    out.loc[sub_idx, "dist_to_road_km"] = np.round(dists, 3)
                    out.loc[sub_idx, "road_density_5km_pts"] = np.asarray(dens, dtype=np.float32)

    return out
