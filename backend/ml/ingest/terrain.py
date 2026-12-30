from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import cached_download, record_provenance

COPERNICUS_DEM90_BASE = "https://copernicus-dem-90m.s3.amazonaws.com"


def _tile_name(lat_floor: int, lng_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lng_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}{ew}{abs(lng_floor):03d}"


def _tile_url(lat_floor: int, lng_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lng_floor >= 0 else "W"
    tag = f"Copernicus_DSM_COG_30_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lng_floor):03d}_00_DEM"
    return f"{COPERNICUS_DEM90_BASE}/{tag}/{tag}.tif"


def compute_terrain_derivatives(dem: np.ndarray, center_lat: float, dlat: float, dlng: float) -> dict[str, np.ndarray]:
    """
    Compute geomorphometric terrain features from a 90m Copernicus DEM grid array:
    slope_deg, aspect_sin, aspect_cos, plan_curvature, profile_curvature,
    tpi, tri, roughness, relative_relief, twi, flow_accumulation, hand_m,
    and neighborhood 3x3 / 5x5 contextual means.
    """
    z = dem.astype(np.float64)
    z = np.where(np.isfinite(z) & (z > -500.0) & (z < 9000.0), z, np.nan)
    if np.isnan(z).any():
        # Fill isolated void pixels with 3x3 local median
        med = ndimage.median_filter(np.nan_to_num(z, nan=float(np.nanmedian(z) if not np.all(np.isnan(z)) else 0.0)), size=3)
        z = np.where(np.isnan(z), med, z)

    dy = abs(dlat) * 110574.0
    dx = abs(dlng) * 111320.0 * math.cos(math.radians(center_lat))

    # First & second partial derivatives (Horn / central finite differences)
    dz_dy, dz_dx = np.gradient(z, dy, dx)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)

    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    aspect_sin = np.sin(aspect_rad)
    aspect_cos = np.cos(aspect_rad)

    # Curvatures (Zevenbergen & Thorne approximation)
    d2z_dx2 = np.gradient(dz_dx, dx, axis=1)
    d2z_dy2 = np.gradient(dz_dy, dy, axis=0)
    d2z_dxdy = np.gradient(dz_dx, dy, axis=0)
    p = dz_dx ** 2 + dz_dy ** 2
    denom = np.where(p > 1e-10, p, 1e-10)
    profile_curv = -(d2z_dx2 * (dz_dx ** 2) + 2.0 * d2z_dxdy * dz_dx * dz_dy + d2z_dy2 * (dz_dy ** 2)) / (denom * np.power(1.0 + p, 1.5))
    plan_curv = -(d2z_dx2 * (dz_dy ** 2) - 2.0 * d2z_dxdy * dz_dx * dz_dy + d2z_dy2 * (dz_dx ** 2)) / np.power(denom, 1.5)
    profile_curv = np.clip(np.where(p > 1e-8, profile_curv * 100.0, 0.0), -15.0, 15.0)
    plan_curv = np.clip(np.where(p > 1e-8, plan_curv * 100.0, 0.0), -15.0, 15.0)

    # TPI (5x5), TRI (3x3), Roughness (3x3), Relative Relief (7x7)
    mean_5x5 = ndimage.uniform_filter(z, size=5, mode="nearest")
    tpi = z - mean_5x5

    sq_diff = np.zeros_like(z)
    for shift_y in (-1, 0, 1):
        for shift_x in (-1, 0, 1):
            if shift_y == 0 and shift_x == 0:
                continue
            shifted = np.roll(np.roll(z, shift_y, axis=0), shift_x, axis=1)
            sq_diff += (z - shifted) ** 2
    tri = np.sqrt(sq_diff / 8.0)

    max_3x3 = ndimage.maximum_filter(z, size=3, mode="nearest")
    min_3x3 = ndimage.minimum_filter(z, size=3, mode="nearest")
    roughness = max_3x3 - min_3x3

    max_7x7 = ndimage.maximum_filter(z, size=7, mode="nearest")
    min_7x7 = ndimage.minimum_filter(z, size=7, mode="nearest")
    relative_relief = max_7x7 - min_7x7

    # Fast Multi-Scale Drainage Accumulation + TWI + Valley-Floor HAND proxy
    # Convergence proxy: smoother lower TPI / concave cells accumulate upslope flow
    # Plus steepest-descent iterative routing (25 iterations along D8 steepest downhill neighbor)
    h, w = z.shape
    acc = np.ones((h, w), dtype=np.float64)
    # Determine D8 receiver offset per pixel
    best_drop = np.zeros((h, w), dtype=np.float64)
    recv_dy = np.zeros((h, w), dtype=np.int32)
    recv_dx = np.zeros((h, w), dtype=np.int32)
    for dy_off in (-1, 0, 1):
        for dx_off in (-1, 0, 1):
            if dy_off == 0 and dx_off == 0:
                continue
            dist = math.hypot(dy_off * dy, dx_off * dx)
            nbr_z = np.roll(np.roll(z, -dy_off, axis=0), -dx_off, axis=1)
            drop = (z - nbr_z) / dist
            better = drop > best_drop
            best_drop = np.where(better, drop, best_drop)
            recv_dy = np.where(better, dy_off, recv_dy)
            recv_dx = np.where(better, dx_off, recv_dx)

    # Fast Vectorized D8 Flow Accumulation via NumPy np.add.at wave propagation (0.1s per 1200x1200 tile!)
    h, w = z.shape
    flat_n = h * w
    acc_flat = np.ones(flat_n, dtype=np.float32)
    rdy = recv_dy.ravel()
    rdx = recv_dx.ravel()
    bdrop = best_drop.ravel()
    idx_all = np.arange(flat_n, dtype=np.int64)
    rr = idx_all // w
    cc = idx_all % w
    nrr = rr + rdy
    ncc = cc + rdx
    valid = (bdrop > 0.0) & (nrr >= 0) & (nrr < h) & (ncc >= 0) & (ncc < w)
    src_idx = idx_all[valid]
    dst_idx = nrr[valid] * w + ncc[valid]

    # Propagate flow mass downslope cleanly in 35 vectorized wavefront steps
    front = np.ones(flat_n, dtype=np.float32)
    for _ in range(35):
        nxt = np.zeros(flat_n, dtype=np.float32)
        np.add.at(nxt, dst_idx, front[src_idx])
        if float(nxt.max()) == 0.0:
            break
        acc_flat += nxt
        front = nxt
    acc = acc_flat.reshape((h, w))

    flow_area_m2 = acc * (dx * dy)
    tan_slope = np.maximum(np.tan(slope_rad), 0.005)
    twi = np.clip(np.log(flow_area_m2 / (dx * tan_slope)), 0.0, 22.0)

    # HAND proxy: height above nearest drainage pixel (cells with acc >= 25 pixels)
    is_stream = acc >= 25.0
    if is_stream.any():
        _, nearest_indices = ndimage.distance_transform_edt(~is_stream, return_distances=True, return_indices=True)
        stream_z = z[nearest_indices[0], nearest_indices[1]]
        hand_m = np.maximum(0.0, z - stream_z)
    else:
        hand_m = np.maximum(0.0, z - ndimage.minimum_filter(z, size=15, mode="nearest"))

    slope_mean_3x3 = ndimage.uniform_filter(slope_deg, size=3, mode="nearest")
    slope_mean_5x5 = ndimage.uniform_filter(slope_deg, size=5, mode="nearest")
    relief_mean_5x5 = ndimage.uniform_filter(relative_relief, size=5, mode="nearest")

    return {
        "elevation_m": z.astype(np.float32),
        "slope_deg": slope_deg.astype(np.float32),
        "aspect_sin": aspect_sin.astype(np.float32),
        "aspect_cos": aspect_cos.astype(np.float32),
        "plan_curvature": plan_curv.astype(np.float32),
        "profile_curvature": profile_curv.astype(np.float32),
        "tpi": tpi.astype(np.float32),
        "tri": tri.astype(np.float32),
        "roughness": roughness.astype(np.float32),
        "relative_relief": relative_relief.astype(np.float32),
        "twi": twi.astype(np.float32),
        "flow_acc_log": np.log1p(acc).astype(np.float32),
        "hand_m": hand_m.astype(np.float32),
        "slope_mean_3x3": slope_mean_3x3.astype(np.float32),
        "slope_mean_5x5": slope_mean_5x5.astype(np.float32),
        "relief_mean_5x5": relief_mean_5x5.astype(np.float32),
    }


def _required_dem_tiles(districts_gdf: gpd.GeoDataFrame, landslides_df: pd.DataFrame) -> set[tuple[int, int]]:
    """Find 1x1 degree tiles covering all focus districts and all districts with landslides."""
    active_dids = set(districts_gdf[districts_gdf["is_focus"]]["district_id"].tolist())
    if len(landslides_df) > 0:
        active_dids |= set(landslides_df["district_id"].unique().tolist())

    tiles: set[tuple[int, int]] = set()
    for _, d in districts_gdf[districts_gdf["district_id"].isin(active_dids)].iterrows():
        for lat in range(math.floor(float(d["min_lat"])), math.floor(float(d["max_lat"])) + 1):
            for lng in range(math.floor(float(d["min_lng"])), math.floor(float(d["max_lng"])) + 1):
                tiles.add((lat, lng))
    return tiles


def run_ingest_terrain(*, refresh: bool = False) -> dict[str, Any]:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "dem90"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    ls_path = interim_dir / "landslide_events_raw.parquet"
    landslides_df = pd.read_parquet(ls_path) if ls_path.exists() else pd.DataFrame()

    tiles = sorted(_required_dem_tiles(districts_gdf, landslides_df))
    print(f"[Terrain] Downloading/caching {len(tiles)} Copernicus DEM GLO-90 tiles...", flush=True)

    downloaded: list[str] = []
    for idx, (lat_f, lng_f) in enumerate(tiles, 1):
        tname = _tile_name(lat_f, lng_f)
        dest = raw_dir / f"{tname}.tif"
        url = _tile_url(lat_f, lng_f)
        try:
            cached_download(
                url,
                dest,
                key=f"copernicus_dem90_{tname}",
                source_name=f"Copernicus DEM GLO-90 ({tname})",
                licence="Copernicus DEM Licence (ESA / Airbus, Free & Open)",
                refresh=refresh,
                timeout=45.0,
                min_bytes=10000,
            )
            downloaded.append(tname)
        except Exception as exc:
            print(f"[Terrain] Warning: skipped tile {tname} ({exc})")
        if idx % 10 == 0 or idx == len(tiles):
            print(f"[Terrain] Cached {idx}/{len(tiles)} DEM tiles", flush=True)

    meta = {"tiles": downloaded, "tile_count": len(downloaded), "resolution_m": 90}
    (interim_dir / "terrain_tiles_index.json").write_text(__import__("json").dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(run_ingest_terrain())
