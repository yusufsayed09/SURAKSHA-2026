from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import shapefile
from shapely.geometry import mapping, shape

from ml.config import BACKEND_DIR, load_ml_config, resolve_path
from ml.ingest.common import (
    UTC_NOW,
    build_district_alias_lookup,
    cached_download,
    normalize_district_token,
)

DATAMEET_BASE = "https://raw.githubusercontent.com/datameet/maps/master/Districts/Census_2011"
SHP_EXTS = ("shp", "dbf", "shx", "prj")


def _approx_area_km2(geom: Any) -> float:
    minx, miny, maxx, maxy = geom.bounds
    mid_lat = (miny + maxy) / 2.0
    kx = 111.320 * math.cos(math.radians(mid_lat))
    ky = 110.574
    return round(float(geom.area) * kx * ky, 2)


def run_ingest_boundaries(*, refresh: bool = False) -> gpd.GeoDataFrame:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "datameet"
    legacy_dir = resolve_path(cfg["paths"]["legacy_raw_dir"]) / "datameet"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    for ext in SHP_EXTS:
        cached_download(
            f"{DATAMEET_BASE}/2011_Dist.{ext}",
            raw_dir / f"2011_Dist.{ext}",
            key=f"datameet_2011_dist_{ext}",
            source_name=f"DataMeet India Districts Census 2011 (.{ext})",
            licence="CC BY 2.5 IN / ODbL",
            existing_fallback=legacy_dir / f"2011_Dist.{ext}",
            refresh=refresh,
            timeout=60.0,
        )

    lookup = build_district_alias_lookup()
    # Map target (district_id) -> spec
    target_specs: dict[str, dict[str, Any]] = {}
    for gname, is_focus in (("focus_districts", True), ("neighbor_districts", False)):
        for d in cfg.get(gname, []):
            target_specs[d["id"]] = {**d, "is_focus": is_focus}

    reader = shapefile.Reader(str(raw_dir / "2011_Dist.shp"), encoding="utf-8", encodingErrors="replace")
    field_names = [f[0] for f in reader.fields[1:]]

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    now_iso = UTC_NOW()

    for shape_rec in reader.iterShapeRecords():
        rec = dict(zip(field_names, shape_rec.record))
        dist_raw = str(rec.get("DISTRICT") or "").strip()
        state_raw = str(rec.get("ST_NM") or "").strip()
        entry = normalize_district_token(dist_raw, lookup)
        if not entry:
            continue
        spec_state = entry["state"].lower()
        st_lower = state_raw.lower()
        if spec_state not in st_lower and st_lower not in spec_state:
            if not (spec_state == "uttarakhand" and "uttaranchal" in st_lower):
                continue

        did = entry["district_id"]
        if did in seen_ids:
            continue
        seen_ids.add(did)

        geom = shape(shape_rec.shape.__geo_interface__)
        if not geom.is_valid:
            geom = geom.buffer(0)
        bounds = geom.bounds
        centroid = geom.centroid
        utm_epsg = 32644 if entry["region_group"] == "himalayas" else 32643

        records.append(
            {
                "district_id": did,
                "district": entry["district_name"],
                "state": entry["state"],
                "region_group": entry["region_group"],
                "is_focus": bool(entry["is_focus"]),
                "lgd_code": entry.get("lgd_code") or str(rec.get("DT_CEN_CD") or ""),
                "census_code": str(rec.get("censuscode") or entry.get("census_code") or ""),
                "centroid_lat": round(float(centroid.y), 6),
                "centroid_lng": round(float(centroid.x), 6),
                "min_lng": round(float(bounds[0]), 6),
                "min_lat": round(float(bounds[1]), 6),
                "max_lng": round(float(bounds[2]), 6),
                "max_lat": round(float(bounds[3]), 6),
                "area_sq_km": _approx_area_km2(geom),
                "utm_epsg": utm_epsg,
                "source": "DataMeet Census 2011 Shapefile (2011_Dist.shp)",
                "download_date": now_iso,
                "geometry": geom,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    gdf.to_parquet(interim_dir / "districts.parquet", index=False)
    gdf.to_file(interim_dir / "districts.geojson", driver="GeoJSON")
    print(f"[Boundaries] Saved {len(gdf)} districts ({gdf['is_focus'].sum()} focus + {(~gdf['is_focus']).sum()} neighbor) -> ml/data/interim/districts.parquet")
    return gdf


if __name__ == "__main__":
    run_ingest_boundaries()
