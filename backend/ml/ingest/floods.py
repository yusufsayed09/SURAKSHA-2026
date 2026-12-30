from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import (
    UTC_NOW,
    build_district_alias_lookup,
    cached_download,
    normalize_district_token,
    read_csv_mac_safe,
)

GH_IFI_BASE = "https://raw.githubusercontent.com/hydrosenselab/India-Flood-Inventory/main"
ZENODO_DFSI_URL = "https://zenodo.org/records/16994648/files/DFSI.csv?download=1"


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    s = str(val).strip()
    if s in ("", "NA", "NaN", "nan", "null", "None", "-", "--"):
        return None
    try:
        num = float(s)
        return num if num == num else None
    except ValueError:
        return None


def _pick(row: dict[str, str], *keys: str) -> str:
    lower = {k.lower(): v for k, v in row.items()}
    for k in keys:
        if k in row and row[k]:
            return row[k]
        if k.lower() in lower and lower[k.lower()]:
            return lower[k.lower()]
    return ""


def _parse_date_strict(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s or s.upper() in ("NA", "NAN", "NULL", "NONE", "-"):
        return None
    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = re.match(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1900 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def _explode_districts(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw.replace(" and ", ",").replace(";", ",").replace("&", ",").replace("/", ",")
    return [tok.strip() for tok in cleaned.split(",") if tok.strip()]


def run_ingest_floods(*, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "floods"
    legacy_dir = resolve_path(cfg["paths"]["legacy_raw_dir"]) / "floods"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    dist_by_id = districts_gdf.set_index("district_id").to_dict(orient="index")
    dist_polys = {row["district_id"]: row["geometry"] for _, row in districts_gdf.iterrows()}
    lookup = build_district_alias_lookup()

    ifi_path = cached_download(
        f"{GH_IFI_BASE}/v3.0/India_Flood_Inventory_v3.csv",
        raw_dir / "India_Flood_Inventory_v3.csv",
        key="ifi_v3_csv",
        source_name="IIT Delhi India Flood Inventory v3 (IFI-Impacts)",
        licence="CC BY-NC 4.0",
        existing_fallback=legacy_dir / "India_Flood_Inventory_v3.csv",
        refresh=refresh,
        timeout=90.0,
    )
    impact_path = cached_download(
        f"{GH_IFI_BASE}/v3.0/District_FloodImpact.csv",
        raw_dir / "District_FloodImpact.csv",
        key="ifi_district_impact_csv",
        source_name="IIT Delhi District Flood Impact Summary (v3)",
        licence="CC BY-NC 4.0",
        refresh=refresh,
        timeout=90.0,
    )
    area_path = cached_download(
        f"{GH_IFI_BASE}/v3.0/District_FloodedArea.csv",
        raw_dir / "District_FloodedArea.csv",
        key="ifi_district_area_csv",
        source_name="IIT Delhi District Flooded Area Summary (v3)",
        licence="CC BY-NC 4.0",
        refresh=refresh,
        timeout=90.0,
    )
    dfsi_path = cached_download(
        ZENODO_DFSI_URL,
        raw_dir / "DFSI.csv",
        key="ifi_dfsi_csv",
        source_name="IIT Delhi District Flood Severity Index (DFSI)",
        licence="CC BY-NC 4.0",
        existing_fallback=legacy_dir / "DFSI.csv",
        refresh=refresh,
        timeout=90.0,
    )

    now_iso = UTC_NOW()
    ifi_rows = read_csv_mac_safe(ifi_path)
    dfsi_rows = read_csv_mac_safe(dfsi_path)
    impact_rows = read_csv_mac_safe(impact_path)
    area_rows = read_csv_mac_safe(area_path)

    # Parse event-level floods exploded to districts
    flood_records: list[dict[str, Any]] = []
    for idx, row in enumerate(ifi_rows):
        uei = _pick(row, "UEI", "Event_ID", "id") or f"IFI-{idx}"
        start_dt = _parse_date_strict(_pick(row, "Start Date", "Start_Date", "StartDate", "Event_Date"))
        end_dt = _parse_date_strict(_pick(row, "End Date", "End_Date", "EndDate")) or start_dt
        if not start_dt:
            continue
        if end_dt < start_dt:
            end_dt = start_dt

        lat = _to_float(_pick(row, "Latitude", "Lat", "latitude"))
        lng = _to_float(_pick(row, "Longitude", "Long", "Lon", "longitude"))
        if lat is not None and lng is not None:
            # Handle swapped coords or (0, 0) / outside India bounding box
            if lat == 0.0 and lng == 0.0:
                lat, lng = None, None
            elif 65.0 <= lat <= 98.0 and 5.0 <= lng <= 38.0:
                lat, lng = lng, lat
            elif not (5.0 <= lat <= 38.0 and 65.0 <= lng <= 98.0):
                lat, lng = None, None

        main_cause = _pick(row, "Main Cause", "Cause", "Main_Cause")
        severity_raw = _pick(row, "Severity", "Event_Severity")
        area_km2 = _to_float(_pick(row, "Area Affected", "Area_Affected", "Area_sqkm"))
        fatality = _to_float(_pick(row, "Human fatality", "Human_fatality", "Fatalities"))
        displaced = _to_float(_pick(row, "Human Displaced", "Human_Displaced", "Displaced"))
        state_str = _pick(row, "State", "States", "ST_NM")
        dist_field = _pick(row, "Districts", "District", "Dist_Name")
        lgd_field = _pick(row, "District_LGD_Codes", "LGD_Codes")

        matched_ids: set[str] = set()
        for tok in _explode_districts(dist_field):
            entry = normalize_district_token(tok, lookup)
            if entry:
                # Guard cross-state name collisions if state specified
                if state_str and entry["state"].lower() not in state_str.lower():
                    if not (entry["state"] == "Uttarakhand" and "uttaranchal" in state_str.lower()):
                        continue
                matched_ids.add(entry["district_id"])

        # Spatial join fallback if point falls inside one of our 26 districts
        if not matched_ids and lat is not None and lng is not None:
            pt = Point(lng, lat)
            for did, poly in dist_polys.items():
                if poly.contains(pt):
                    matched_ids.add(did)
                    break

        for did in sorted(matched_ids):
            dmeta = dist_by_id[did]
            flood_records.append(
                {
                    "event_id": f"ifi-{did}-{uei}",
                    "uei": uei,
                    "district_id": did,
                    "district": dmeta["district"],
                    "state": dmeta["state"],
                    "region_group": dmeta["region_group"],
                    "is_focus": bool(dmeta["is_focus"]),
                    "disaster_type": "flood",
                    "start_date": start_dt,
                    "end_date": end_dt,
                    "latitude": lat,
                    "longitude": lng,
                    "main_cause": main_cause or None,
                    "severity_raw": severity_raw or None,  # EXCLUDE from nowcast features!
                    "area_affected_sqkm": area_km2,         # EXCLUDE from nowcast features!
                    "human_fatality": fatality,             # EXCLUDE from nowcast features!
                    "human_displaced": displaced,           # EXCLUDE from nowcast features!
                    "district_lgd_raw": lgd_field or None,
                    "source": "IIT Delhi India Flood Inventory v3 (IFI-Impacts)",
                    "download_date": now_iso,
                }
            )

    floods_df = pd.DataFrame(flood_records)

    # Static district flood indices (DFSI + FloodedArea + FloodImpact) - numeric summary only
    static_rows: dict[str, dict[str, Any]] = {}
    for did, meta in dist_by_id.items():
        static_rows[did] = {
            "district_id": did,
            "district": meta["district"],
            "state": meta["state"],
            "dfsi_score": 0.0,
            "ifi_impact_events": 0,
            "ifi_flooded_area_pct": 0.0,
        }

    for r in dfsi_rows:
        d_tok = _pick(r, "District", "Dist_Name", "Districts")
        entry = normalize_district_token(d_tok, lookup)
        if entry and entry["district_id"] in static_rows:
            val = _to_float(_pick(r, "DFSI", "DFSI_Score", "Index"))
            if val is not None:
                static_rows[entry["district_id"]]["dfsi_score"] = max(
                    static_rows[entry["district_id"]]["dfsi_score"], float(val)
                )

    for r in impact_rows:
        d_tok = _pick(r, "District", "Dist_Name", "Districts")
        entry = normalize_district_token(d_tok, lookup)
        if entry and entry["district_id"] in static_rows:
            val = _to_float(_pick(r, "Total_Events", "Flood_Events", "Count", "Frequency"))
            if val is not None:
                static_rows[entry["district_id"]]["ifi_impact_events"] = int(val)

    for r in area_rows:
        d_tok = _pick(r, "District", "Dist_Name", "Districts")
        entry = normalize_district_token(d_tok, lookup)
        if entry and entry["district_id"] in static_rows:
            val = _to_float(_pick(r, "Flooded_Area_Pct", "Mean_Flooded_Area", "Flooded_Area"))
            if val is not None:
                static_rows[entry["district_id"]]["ifi_flooded_area_pct"] = float(val)

    static_df = pd.DataFrame(list(static_rows.values()))

    floods_df.to_parquet(interim_dir / "flood_events_raw.parquet", index=False)
    static_df.to_parquet(interim_dir / "district_flood_indices.parquet", index=False)
    print(
        f"[Floods] Parsed {len(floods_df)} district-flood rows across {floods_df['district'].nunique() if len(floods_df) else 0} districts "
        f"(focus districts: {len(floods_df[floods_df['is_focus']]) if len(floods_df) else 0})"
    )
    return floods_df, static_df


if __name__ == "__main__":
    run_ingest_floods()
