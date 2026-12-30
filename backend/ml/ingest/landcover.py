from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import cached_download

WORLDCOVER_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"

# WorldCover v200 classes:
# 10=Tree cover, 20=Shrubland, 30=Grassland, 40=Cropland, 50=Built-up,
# 60=Bare/sparse, 70=Snow/ice, 80=Permanent water, 90=Herbaceous wetland, 95=Mangroves, 100=Moss/lichen


def _wc_tile_tag(lat: float, lng: float) -> tuple[str, int, int]:
    wlat = (math.floor(lat) // 3) * 3
    wlng = (math.floor(lng) // 3) * 3
    ns = "N" if wlat >= 0 else "S"
    ew = "E" if wlng >= 0 else "W"
    return f"{ns}{abs(wlat):02d}{ew}{abs(wlng):03d}", wlat, wlng


def run_ingest_landcover(*, refresh: bool = False) -> dict[str, Any]:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "worldcover"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    ls_path = interim_dir / "landslide_events_raw.parquet"
    landslides_df = pd.read_parquet(ls_path) if ls_path.exists() else pd.DataFrame()

    # Select WorldCover 3x3 degree tiles covering all focus districts and major landslide clusters
    tiles: dict[str, tuple[int, int]] = {}
    for _, d in districts_gdf[districts_gdf["is_focus"]].iterrows():
        for lat in range(math.floor(float(d["min_lat"])), math.floor(float(d["max_lat"])) + 1):
            for lng in range(math.floor(float(d["min_lng"])), math.floor(float(d["max_lng"])) + 1):
                tag, wlat, wlng = _wc_tile_tag(lat + 0.1, lng + 0.1)
                tiles[tag] = (wlat, wlng)
    if len(landslides_df) > 0:
        for _, r in landslides_df.iterrows():
            tag, wlat, wlng = _wc_tile_tag(float(r["latitude"]), float(r["longitude"]))
            tiles[tag] = (wlat, wlng)

    print(f"[LandCover] Downloading/caching {len(tiles)} ESA WorldCover 2021 v200 tiles: {sorted(tiles)}", flush=True)
    cached_tags: list[str] = []
    for idx, (tag, (wlat, wlng)) in enumerate(sorted(tiles.items()), 1):
        fname = f"ESA_WorldCover_10m_2021_v200_{tag}_Map.tif"
        url = f"{WORLDCOVER_BASE}/{fname}"
        dest = raw_dir / fname
        try:
            cached_download(
                url,
                dest,
                key=f"worldcover_v200_{tag}",
                source_name=f"ESA WorldCover 10m 2021 v200 ({tag})",
                licence="CC BY 4.0 (ESA WorldCover Consortium)",
                refresh=refresh,
                timeout=180.0,
                min_bytes=100000,
            )
            cached_tags.append(tag)
            print(f"[LandCover] Cached {idx}/{len(tiles)}: {fname} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        except Exception as exc:
            print(f"[LandCover] Warning: failed downloading {fname}: {exc}")

    meta = {"tiles": cached_tags, "count": len(cached_tags), "tile_span_deg": 3}
    (interim_dir / "worldcover_tiles_index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(run_ingest_landcover())
