from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import tifffile

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import cached_download

SOILGRIDS_WCS_BASE = "https://maps.isric.org/mapserv"
REGION_BBOXES = {
    "western_ghats": (73.4, 9.5, 77.9, 18.2),
    "himalayas": (77.5, 28.5, 81.2, 31.6),
}
SOIL_LAYERS = {
    "clay": ("clay_5-15cm_mean", "soil_clay_g_kg"),
    "sand": ("sand_5-15cm_mean", "soil_sand_g_kg"),
    "silt": ("silt_5-15cm_mean", "soil_silt_g_kg"),
    "bdod": ("bdod_5-15cm_mean", "soil_bulk_density_cg_cm3"),
}


def run_ingest_soil_geology(*, refresh: bool = False) -> dict[str, Any]:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "soil"
    geol_dir = resolve_path(cfg["paths"]["raw_dir"]) / "geology"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    geol_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    for region_tag, (min_lon, min_lat, max_lon, max_lat) in REGION_BBOXES.items():
        for prop_key, (cov_id, col_name) in SOIL_LAYERS.items():
            url = (
                f"{SOILGRIDS_WCS_BASE}?map=/map/{prop_key}.map&SERVICE=WCS&VERSION=2.0.1"
                f"&REQUEST=GetCoverage&COVERAGEID={cov_id}"
                f"&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
                f"&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
                f"&SUBSET=Long({min_lon},{max_lon})&SUBSET=Lat({min_lat},{max_lat})"
                f"&FORMAT=image/tiff"
            )
            dest = raw_dir / f"soilgrids_{region_tag}_{prop_key}_5_15cm.tif"
            try:
                cached_download(
                    url,
                    dest,
                    key=f"soilgrids_wcs_{region_tag}_{prop_key}",
                    source_name=f"ISRIC SoilGrids v2.0 WCS ({prop_key} 5-15cm — {region_tag})",
                    licence="CC BY 4.0 (ISRIC World Soil Information)",
                    refresh=refresh,
                    timeout=90.0,
                    min_bytes=10000,
                )
                downloaded.append(dest.name)
                print(f"[Soil] Cached {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
            except Exception as exc:
                print(f"[Soil] Warning: WCS failed for {region_tag}/{prop_key}: {exc}")

    # Summary district centroids for data_quality.md logging
    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    sample_rows: list[dict[str, Any]] = []
    for region_tag in REGION_BBOXES:
        sub_d = districts_gdf[districts_gdf["region_group"] == region_tag]
        if len(sub_d) == 0:
            continue
        grids: dict[str, tuple[np.ndarray, float, float, float, float, int, int]] = {}
        for prop_key, (_, col_name) in SOIL_LAYERS.items():
            fpath = raw_dir / f"soilgrids_{region_tag}_{prop_key}_5_15cm.tif"
            if fpath.exists():
                with tifffile.TiffFile(str(fpath)) as tif:
                    page = tif.pages[0]
                    arr = page.asarray().astype(np.float32)
                    tags = {t.name: t.value for t in page.tags.values()}
                    tie = tags.get("ModelTiepointTag", (0, 0, 0, 0.0, 0.0, 0.0))
                    scale = tags.get("ModelPixelScaleTag", (0.0025, 0.0025, 0.0))
                    grids[col_name] = (
                        arr,
                        float(tie[3]),
                        float(tie[4]),
                        float(scale[0]),
                        float(scale[1]),
                        arr.shape[0],
                        arr.shape[1],
                    )
        for _, d in sub_d.iterrows():
            la, lo = float(d["centroid_lat"]), float(d["centroid_lng"])
            row = {"district_id": d["district_id"], "district": d["district"], "latitude": la, "longitude": lo}
            for col_name, (arr, x0, y0, dlng, dlat, h, w) in grids.items():
                c = min(w - 1, max(0, round((lo - x0) / dlng)))
                r = min(h - 1, max(0, round((y0 - la) / dlat)))
                v = float(arr[r, c])
                row[col_name] = v if v > 0 else np.nan
            sample_rows.append(row)

    pd.DataFrame(sample_rows).to_parquet(interim_dir / "soil_samples.parquet", index=False)

    geol_files = list(geol_dir.glob("*.geojson")) + list(geol_dir.glob("*.shp"))
    if geol_files:
        print(f"[Geology] Found {len(geol_files)} manual GSI geology files in ml/data/raw/geology/")
    else:
        print("[Geology] Note: GSI Bhukosh 1:2M lithology/faults require portal login; documented manual instructions in docs/ml/DATA_SOURCES.md")

    meta = {"wcs_tiles": downloaded, "tile_count": len(downloaded)}
    (interim_dir / "soil_wcs_index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(run_ingest_soil_geology())
