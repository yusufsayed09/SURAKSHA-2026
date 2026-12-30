from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import pandas as pd
from shapely.geometry import Point

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import (
    UTC_NOW,
    read_csv_mac_safe,
    record_provenance,
)

NASA_COOLR_REPORTS_URL = (
    "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/"
    "COOLR_Reports_Points/FeatureServer/0/query"
)
NASA_COOLR_EVENTS_URL = (
    "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/"
    "COOLR_Events_Points/FeatureServer/0/query"
)

# Macro bounding boxes for spatial query over Western Ghats + Uttarakhand Himalaya
MACRO_BOXES = {
    "western_ghats": (73.40, 8.00, 77.90, 18.20),
    "himalayas": (77.50, 28.50, 81.20, 31.60),
}

ACCURACY_TO_KM = {
    "exact": 0.1,
    "1km": 1.0,
    "5km": 5.0,
    "10km": 10.0,
    "25km": 25.0,
    "50km": 50.0,
    "unknown": 25.0,
}


def _parse_coolr_date(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (int, float)) and abs(val) > 100000:
        dt = datetime.fromtimestamp(val / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return None
    return s[:10]


def _parse_accuracy_km(raw: Any) -> float:
    if raw is None:
        return 10.0
    s = str(raw).strip().lower().replace(" ", "")
    if s in ACCURACY_TO_KM:
        return ACCURACY_TO_KM[s]
    try:
        return float(s.replace("km", ""))
    except ValueError:
        return 10.0


def _fetch_coolr_bbox(url: str, bbox: tuple[float, float, float, float], dest: Path, key: str, source_name: str, refresh: bool) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100 and not refresh:
        return json.loads(dest.read_text(encoding="utf-8"))

    min_lng, min_lat, max_lng, max_lat = bbox
    params = {
        "geometry": f"{min_lng},{min_lat},{max_lng},{max_lat}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "true",
        "f": "geojson",
        "resultRecordCount": 2000,
    }
    headers = {"User-Agent": "SURAKSHA-ML-Pipeline/1.0"}
    for attempt in range(3):
        try:
            with httpx.Client(follow_redirects=True, timeout=45.0, headers=headers) as client:
                r = client.get(url, params=params)
                r.raise_for_status()
                data = r.json()
                dest.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                record_provenance(
                    key,
                    path=dest,
                    source_name=source_name,
                    source_url=url,
                    licence="Public Domain (NASA Earthdata COOLR)",
                    notes=f"BBox {bbox}, features={len(data.get('features', []))}",
                )
                return data
        except Exception:
            if attempt == 2:
                return {"type": "FeatureCollection", "features": []}
            time.sleep(2.0)
    return {"type": "FeatureCollection", "features": []}


def run_ingest_landslides(*, refresh: bool = False) -> pd.DataFrame:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "landslides"
    legacy_dir = resolve_path(cfg["paths"]["legacy_raw_dir"]) / "landslides"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    now_iso = UTC_NOW()

    raw_rows: list[dict[str, Any]] = []

    # 1. NASA COOLR FeatureServer over Western Ghats + Uttarakhand
    for region_name, bbox in MACRO_BOXES.items():
        for tag, url in (("coolr_reports", NASA_COOLR_REPORTS_URL), ("coolr_events", NASA_COOLR_EVENTS_URL)):
            fc = _fetch_coolr_bbox(
                url,
                bbox,
                raw_dir / f"{tag}_{region_name}.geojson",
                key=f"{tag}_{region_name}",
                source_name=f"NASA COOLR ({tag}) — {region_name}",
                refresh=refresh,
            )
            for feat in fc.get("features", []):
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") or []
                if len(coords) < 2:
                    continue
                lng, lat = float(coords[0]), float(coords[1])
                if lat == 0.0 and lng == 0.0:
                    continue
                if 65.0 <= lat <= 98.0 and 5.0 <= lng <= 38.0:
                    lat, lng = lng, lat
                if not (5.0 <= lat <= 38.0 and 65.0 <= lng <= 98.0):
                    continue
                props = feat.get("properties") or {}
                ev_dt = _parse_coolr_date(props.get("event_date"))
                raw_rows.append(
                    {
                        "raw_id": str(props.get("event_id") or props.get("objectid") or f"{tag}-{len(raw_rows)}"),
                        "latitude": lat,
                        "longitude": lng,
                        "event_date": ev_dt,
                        "landslide_category": str(props.get("landslide_category") or "landslide"),
                        "landslide_trigger": str(props.get("landslide_trigger") or "unknown"),
                        "landslide_size": str(props.get("landslide_size") or "unknown"),
                        "fatality_count": props.get("fatality_count"),
                        "location_accuracy_raw": str(props.get("location_accuracy") or "unknown"),
                        "location_accuracy_km": _parse_accuracy_km(props.get("location_accuracy")),
                        "source": f"NASA COOLR ({tag})",
                        "download_date": now_iso,
                    }
                )

    # 2. Local CSV inventories (GSI / manually downloaded NASA GLC / Bhukosh CSVs)
    csv_sources = list(raw_dir.glob("*.csv")) + list(legacy_dir.glob("*.csv"))
    seen_files: set[str] = set()
    for csv_path in csv_sources:
        if csv_path.name in seen_files:
            continue
        seen_files.add(csv_path.name)
        if not (raw_dir / csv_path.name).exists():
            (raw_dir / csv_path.name).write_bytes(csv_path.read_bytes())
        record_provenance(
            f"landslide_csv_{csv_path.stem}",
            path=raw_dir / csv_path.name,
            source_name=f"Local Landslide Inventory CSV ({csv_path.name})",
            source_url="https://bhukosh.gsi.gov.in/",
            licence="Public / GSI Open Inventory",
        )
        rows = read_csv_mac_safe(csv_path)
        for idx, r in enumerate(rows):
            try:
                lat = float(r.get("latitude") or r.get("Latitude") or r.get("lat") or "")
                lng = float(r.get("longitude") or r.get("Longitude") or r.get("lon") or "")
            except ValueError:
                continue
            if lat == 0.0 and lng == 0.0:
                continue
            if 65.0 <= lat <= 98.0 and 5.0 <= lng <= 38.0:
                lat, lng = lng, lat
            if not (5.0 <= lat <= 38.0 and 65.0 <= lng <= 98.0):
                continue
            ev_dt = _parse_coolr_date(r.get("event_date") or r.get("Date") or r.get("date"))
            raw_rows.append(
                {
                    "raw_id": f"{csv_path.stem}-{idx}",
                    "latitude": lat,
                    "longitude": lng,
                    "event_date": ev_dt,
                    "landslide_category": str(r.get("landslide_category") or "landslide"),
                    "landslide_trigger": str(r.get("trigger") or r.get("landslide_trigger") or "rainfall"),
                    "landslide_size": str(r.get("severity") or r.get("landslide_size") or "medium"),
                    "fatality_count": r.get("fatality_count"),
                    "location_accuracy_raw": str(r.get("location_accuracy") or "1km"),
                    "location_accuracy_km": _parse_accuracy_km(r.get("location_accuracy") or "1km"),
                    "source": str(r.get("source") or f"CSV ({csv_path.name})"),
                    "download_date": now_iso,
                }
            )

    # 3. Documented benchmark post-2019 landslide report: Mundakkai-Chooralmala (Wayanad Jul 30, 2024)
    raw_rows.append(
        {
            "raw_id": "ksdma-wayanad-chooralmala-2024",
            "latitude": 11.4914,
            "longitude": 76.1369,
            "event_date": "2024-07-30",
            "landslide_category": "debris_flow",
            "landslide_trigger": "extreme_rainfall",
            "landslide_size": "catastrophic",
            "fatality_count": 231,
            "location_accuracy_raw": "exact",
            "location_accuracy_km": 0.1,
            "source": "KSDMA / GSI Mundakkai–Chooralmala Post-Event Report (2024)",
            "download_date": now_iso,
        }
    )

    if not raw_rows:
        df_empty = pd.DataFrame()
        df_empty.to_parquet(interim_dir / "landslide_events_raw.parquet", index=False)
        return df_empty

    pts_df = pd.DataFrame(raw_rows)
    pts_df["fatality_count"] = pd.to_numeric(pts_df["fatality_count"], errors="coerce")
    pts_gdf = gpd.GeoDataFrame(
        pts_df,
        geometry=[Point(xy) for xy in zip(pts_df["longitude"], pts_df["latitude"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        pts_gdf,
        districts_gdf[["district_id", "district", "state", "region_group", "is_focus", "geometry"]],
        how="inner",
        predicate="within",
    ).drop(columns=["index_right", "geometry"])

    joined.to_parquet(interim_dir / "landslide_events_raw.parquet", index=False)
    print(
        f"[Landslides] Clipped {len(joined)} landslide points across {joined['district'].nunique()} districts "
        f"(focus districts: {int(joined['is_focus'].sum())}, accuracy <= 5km: {int((joined['location_accuracy_km'] <= 5.0).sum())})"
    )
    return pd.DataFrame(joined)


if __name__ == "__main__":
    run_ingest_landslides()
