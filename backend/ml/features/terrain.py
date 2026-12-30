from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from ml.config import load_ml_config, resolve_path
from ml.ingest.terrain import _tile_name, compute_terrain_derivatives

TERRAIN_FEATURE_COLS = [
    "elevation_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "plan_curvature",
    "profile_curvature",
    "tpi",
    "tri",
    "roughness",
    "relative_relief",
    "twi",
    "flow_acc_log",
    "hand_m",
    "slope_mean_3x3",
    "slope_mean_5x5",
    "relief_mean_5x5",
]


def load_dem_tile(tile_path: Path) -> tuple[dict[str, np.ndarray], float, float, float, float, int, int]:
    """Read 1x1 deg Copernicus DEM 90m GeoTIFF via tifffile and cache all 16 geomorphometric layers as .npz."""
    cfg = load_ml_config()
    cache_dir = resolve_path(cfg["paths"]["interim_dir"]) / "dem_derivs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / f"{tile_path.stem}.npz"

    with tifffile.TiffFile(str(tile_path)) as tif:
        page = tif.pages[0]
        tags = {t.name: t.value for t in page.tags.values()}
        tie = tags.get("ModelTiepointTag", (0, 0, 0, 0.0, 0.0, 0.0))
        scale = tags.get("ModelPixelScaleTag", (1.0 / 1200.0, 1.0 / 1200.0, 0.0))
        x0 = float(tie[3])
        y0 = float(tie[4])
        dlng = float(scale[0])
        dlat = float(scale[1])
        h, w = page.shape[:2]
        if cache_npz.exists():
            try:
                with open(cache_npz, "rb") as fh:
                    with np.load(fh) as npz:
                        derivs = {k: np.array(npz[k]) for k in npz.files}
                if len(derivs) >= len(TERRAIN_FEATURE_COLS):
                    return derivs, x0, y0, dlng, dlat, h, w
            except Exception:
                pass
            cache_npz.unlink(missing_ok=True)
        arr = page.asarray()

    center_lat = y0 - (h * dlat) / 2.0
    derivs = compute_terrain_derivatives(arr, center_lat, dlat, dlng)
    tmp_npz = cache_dir / f"{tile_path.stem}.tmp.npz"
    np.savez(tmp_npz, **derivs)
    tmp_npz.replace(cache_npz)
    return derivs, x0, y0, dlng, dlat, h, w


def sample_terrain_for_points(points_df: pd.DataFrame, *, raw_dem_dir: Path | None = None) -> pd.DataFrame:
    """
    Extract exact 90m Copernicus DEM terrain features for a DataFrame with `latitude` & `longitude`.
    Groups by 1x1 deg tile so each DEM tile is derived at most once.
    """
    cfg = load_ml_config()
    dem_dir = raw_dem_dir or (resolve_path(cfg["paths"]["raw_dir"]) / "dem90")
    out = pd.DataFrame(index=points_df.index)
    for col in TERRAIN_FEATURE_COLS:
        out[col] = np.nan

    if len(points_df) == 0:
        return out

    lats = points_df["latitude"].to_numpy(dtype=np.float64)
    lngs = points_df["longitude"].to_numpy(dtype=np.float64)
    tile_tags = [_tile_name(math.floor(la), math.floor(lo)) for la, lo in zip(lats, lngs)]
    idx_series = pd.Series(points_df.index, index=range(len(points_df)))

    tag_groups: dict[str, list[int]] = {}
    for pos, tag in enumerate(tile_tags):
        tag_groups.setdefault(tag, []).append(pos)

    for tag, positions in tag_groups.items():
        tpath = dem_dir / f"{tag}.tif"
        if not tpath.exists():
            continue
        derivs, x0, y0, dlng, dlat, h, w = load_dem_tile(tpath)
        pos_arr = np.asarray(positions, dtype=np.int64)
        sub_lats = lats[pos_arr]
        sub_lngs = lngs[pos_arr]
        cols = np.clip(np.round((sub_lngs - x0) / dlng).astype(np.int64), 0, w - 1)
        rows = np.clip(np.round((y0 - sub_lats) / dlat).astype(np.int64), 0, h - 1)
        df_indices = idx_series.iloc[pos_arr].to_numpy()
        for feat_name, grid in derivs.items():
            out.loc[df_indices, feat_name] = grid[rows, cols]

    return out
