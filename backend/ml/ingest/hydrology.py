from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import pandas as pd
from shapely.geometry import LineString, Point

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import record_provenance

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

MACRO_BBOXES = {
    "wg_south": (10.50, 74.50, 14.50, 77.20),
    "wg_north": (14.50, 73.20, 18.00, 75.50),
    "uttarakhand": (28.70, 77.60, 31.50, 81.00),
}


def _overpass_fetch(query: str) -> dict[str, Any]:
    headers = {
        "User-Agent": "SURAKSHA-Disaster-Support/1.0",
        "Accept": "application/json",
    }
    last_err: Exception | None = None
    for url in OVERPASS_URLS:
        for attempt in range(2):
            try:
                with httpx.Client(follow_redirects=True, timeout=65.0, headers=headers) as client:
                    r = client.post(url, data={"data": query})
                    r.raise_for_status()
                    data = r.json()
                    if "elements" in data:
                        return data
            except Exception as exc:
                last_err = exc
                time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Overpass mirrors failed: {last_err}")


def _extract_lines(osm_json: dict[str, Any], region_tag: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rivers: list[dict[str, Any]] = []
    roads: list[dict[str, Any]] = []

    for el in osm_json.get("elements", []):
        tags = el.get("tags") or {}
        geom = el.get("geometry") or []
        if el.get("type") == "way" and len(geom) >= 2:
            coords = [(float(p["lon"]), float(p["lat"])) for p in geom if "lat" in p and "lon" in p]
            if len(coords) < 2:
                continue
            line = LineString(coords)
            if "waterway" in tags:
                ww = tags["waterway"]
                order = 3 if ww == "river" else 2 if ww in ("canal", "drain") else 1
                rivers.append(
                    {
                        "source_tag": region_tag,
                        "waterway": ww,
                        "stream_order_proxy": order,
                        "name": tags.get("name") or ww,
                        "geometry": line,
                    }
                )
            elif "highway" in tags:
                roads.append(
                    {
                        "source_tag": region_tag,
                        "highway": tags["highway"],
                        "geometry": line,
                    }
                )
    return rivers, roads


def run_ingest_hydrology(*, refresh: bool = False) -> dict[str, int]:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "osm"
    legacy_dir = resolve_path(cfg["paths"]["legacy_raw_dir"]) / "osm"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    all_rivers: list[dict[str, Any]] = []
    all_roads: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Load detailed cached extracts for our 4 focus districts
    for d in cfg["focus_districts"]:
        did = d["id"]
        legacy_path = legacy_dir / f"{did}.json"
        dest_path = raw_dir / f"{did}.json"
        if legacy_path.exists() and not dest_path.exists():
            dest_path.write_bytes(legacy_path.read_bytes())
        if dest_path.exists():
            record_provenance(
                f"osm_focus_{did}",
                path=dest_path,
                source_name=f"OpenStreetMap Overpass Detailed Extract — {d['name']}",
                source_url=OVERPASS_URLS[0],
                licence="ODbL (OpenStreetMap contributors)",
            )
            data = json.loads(dest_path.read_text(encoding="utf-8"))
            rv, rd = _extract_lines(data, did)
            all_rivers.extend(rv)
            all_roads.extend(rd)
            seen_ids.add(did)

    # 2. Fetch 3 macro-regional Overpass extracts for rivers & major highways across neighbor districts
    for mtag, (s_lat, w_lng, n_lat, e_lng) in MACRO_BBOXES.items():
        cache_path = raw_dir / f"macro_{mtag}.json"
        if cache_path.exists() and cache_path.stat().st_size > 200 and not refresh:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            bbox = f"{s_lat:.2f},{w_lng:.2f},{n_lat:.2f},{e_lng:.2f}"
            query = f"""
[out:json][timeout:55];
(
  way["waterway"="river"]({bbox});
  way["highway"~"^(trunk|primary)$"]({bbox});
);
out geom qt;
"""
            try:
                print(f"[Hydrology] Querying Overpass macro bbox {mtag} ({bbox})...", flush=True)
                data = _overpass_fetch(query)
                cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                record_provenance(
                    f"osm_macro_{mtag}",
                    path=cache_path,
                    source_name=f"OpenStreetMap Overpass Macro Rivers & Highways — {mtag}",
                    source_url=OVERPASS_URLS[0],
                    licence="ODbL (OpenStreetMap contributors)",
                )
            except Exception as exc:
                print(f"[Hydrology] Warning: Overpass failed for {mtag}: {exc}")
                data = {"elements": []}
            time.sleep(2.0)

        rv, rd = _extract_lines(data, mtag)
        all_rivers.extend(rv)
        all_roads.extend(rd)

    rivers_gdf = gpd.GeoDataFrame(all_rivers, geometry="geometry", crs="EPSG:4326") if all_rivers else gpd.GeoDataFrame(columns=["source_tag", "waterway", "stream_order_proxy", "name", "geometry"], crs="EPSG:4326")
    roads_gdf = gpd.GeoDataFrame(all_roads, geometry="geometry", crs="EPSG:4326") if all_roads else gpd.GeoDataFrame(columns=["source_tag", "highway", "geometry"], crs="EPSG:4326")

    rivers_gdf.to_parquet(interim_dir / "osm_rivers.parquet", index=False)
    roads_gdf.to_parquet(interim_dir / "osm_roads.parquet", index=False)
    print(f"[Hydrology] Saved {len(rivers_gdf)} rivers/streams & {len(roads_gdf)} highway segments -> ml/data/interim/")
    return {"rivers": len(rivers_gdf), "roads": len(roads_gdf)}


if __name__ == "__main__":
    run_ingest_hydrology()
