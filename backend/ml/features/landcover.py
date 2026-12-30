from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from ml.config import load_ml_config, resolve_path
from ml.ingest.landcover import _wc_tile_tag
from ml.ingest.soil_geology import SOIL_LAYERS

LANDCOVER_SOIL_COLS = [
    "lc_code",
    "lc_tree_frac_5x5",
    "lc_builtup_frac_5x5",
    "lc_bare_frac_5x5",
    "lc_cropland_frac_5x5",
    "lc_water_frac_5x5",
    "soil_clay_g_kg",
    "soil_sand_g_kg",
    "soil_silt_g_kg",
    "soil_bulk_density_cg_cm3",
]


def _load_worldcover_overview(tile_path: Path) -> tuple[dict[str, np.ndarray], float, float, float, float, int, int] | None:
    try:
        with tifffile.TiffFile(str(tile_path)) as tif:
            p0 = tif.pages[0]
            tags0 = {t.name: t.value for t in p0.tags.values()}
            tie0 = tags0.get("ModelTiepointTag", (0, 0, 0, 0.0, 0.0, 0.0))
            x0 = float(tie0[3])
            y0 = float(tie0[4])
            page_idx = min(3, len(tif.pages) - 1)
            ov = tif.pages[page_idx].asarray()
            h, w = ov.shape[:2]
            dlng = 3.0 / float(w)
            dlat = 3.0 / float(h)
    except Exception:
        return None

    grids = {
        "lc_code": ov.astype(np.float32),
        "lc_tree_frac_5x5": ndimage.uniform_filter((ov == 10).astype(np.float32), size=5, mode="nearest"),
        "lc_cropland_frac_5x5": ndimage.uniform_filter((ov == 40).astype(np.float32), size=5, mode="nearest"),
        "lc_builtup_frac_5x5": ndimage.uniform_filter((ov == 50).astype(np.float32), size=5, mode="nearest"),
        "lc_bare_frac_5x5": ndimage.uniform_filter((ov == 60).astype(np.float32), size=5, mode="nearest"),
        "lc_water_frac_5x5": ndimage.uniform_filter(np.isin(ov, [80, 90, 95]).astype(np.float32), size=5, mode="nearest"),
    }
    return grids, x0, y0, dlng, dlat, h, w


def sample_landcover_soil_for_points(points_df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_ml_config()
    wc_dir = resolve_path(cfg["paths"]["raw_dir"]) / "worldcover"
    soil_dir = resolve_path(cfg["paths"]["raw_dir"]) / "soil"
    out = pd.DataFrame(index=points_df.index)
    for col in LANDCOVER_SOIL_COLS:
        out[col] = np.nan

    if len(points_df) == 0:
        return out

    lats = points_df["latitude"].to_numpy(dtype=np.float64)
    lngs = points_df["longitude"].to_numpy(dtype=np.float64)
    idx_series = pd.Series(points_df.index, index=range(len(points_df)))

    # 1. Sample ESA WorldCover v200 COG overviews
    tag_groups: dict[str, list[int]] = {}
    for pos, (la, lo) in enumerate(zip(lats, lngs)):
        tag, _, _ = _wc_tile_tag(la, lo)
        tag_groups.setdefault(tag, []).append(pos)

    for tag, positions in tag_groups.items():
        fpath = wc_dir / f"ESA_WorldCover_10m_2021_v200_{tag}_Map.tif"
        if not fpath.exists():
            continue
        loaded = _load_worldcover_overview(fpath)
        if not loaded:
            continue
        grids, x0, y0, dlng, dlat, h, w = loaded
        pos_arr = np.asarray(positions, dtype=np.int64)
        cols = np.clip(np.round((lngs[pos_arr] - x0) / dlng).astype(np.int64), 0, w - 1)
        rows = np.clip(np.round((y0 - lats[pos_arr]) / dlat).astype(np.int64), 0, h - 1)
        df_indices = idx_series.iloc[pos_arr].to_numpy()
        for fname, grid in grids.items():
            out.loc[df_indices, fname] = grid[rows, cols]

    # 2. Sample ISRIC SoilGrids WCS 250m GeoTIFFs directly per macro region
    is_him = lats > 24.0
    for region_tag, mask in (("western_ghats", ~is_him), ("himalayas", is_him)):
        if not mask.any():
            continue
        sub_lats = lats[mask]
        sub_lngs = lngs[mask]
        sub_idx = points_df.index[mask]
        for prop_key, (_, col_name) in SOIL_LAYERS.items():
            spath = soil_dir / f"soilgrids_{region_tag}_{prop_key}_5_15cm.tif"
            if not spath.exists():
                continue
            with tifffile.TiffFile(str(spath)) as tif:
                page = tif.pages[0]
                arr = page.asarray().astype(np.float32)
                tags = {t.name: t.value for t in page.tags.values()}
                tie = tags.get("ModelTiepointTag", (0, 0, 0, 0.0, 0.0, 0.0))
                scale = tags.get("ModelPixelScaleTag", (0.0025, 0.0025, 0.0))
                x0, y0 = float(tie[3]), float(tie[4])
                dlng, dlat = float(scale[0]), float(scale[1])
                h, w = arr.shape[:2]
                cols = np.clip(np.round((sub_lngs - x0) / dlng).astype(np.int64), 0, w - 1)
                rows = np.clip(np.round((y0 - sub_lats) / dlat).astype(np.int64), 0, h - 1)
                vals = arr[rows, cols]
                vals = np.where(vals > 0.0, vals, np.nan)
                out.loc[sub_idx, col_name] = vals

    return out
