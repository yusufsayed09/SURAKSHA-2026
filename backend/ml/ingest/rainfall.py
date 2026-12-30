from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd

from ml.config import load_ml_config, resolve_path
from ml.ingest.common import UTC_NOW, record_provenance

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def _fetch_open_meteo_daily(
    client: httpx.Client,
    lat: float,
    lng: float,
    start_date: str,
    end_date: str,
    cache_path: Path,
    *,
    key: str,
    district_name: str,
    is_focus: bool,
    refresh: bool = False,
) -> dict[str, Any] | None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 200 and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    params = {
        "latitude": round(lat, 4),
        "longitude": round(lng, 4),
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,rain_sum,precipitation_hours,temperature_2m_max,et0_fao_evapotranspiration",
        "timezone": "Asia/Kolkata",
    }
    max_attempts = 4 if is_focus else 2
    for attempt in range(max_attempts):
        try:
            resp = client.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=45.0)
            if resp.status_code == 429:
                if not is_focus:
                    return None
                wait_sec = 10.0 * (attempt + 1)
                print(f"[Rainfall] Rate-limited (429) on {district_name}; sleeping {wait_sec:.0f}s...", flush=True)
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            data = resp.json()
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            record_provenance(
                key,
                path=cache_path,
                source_name=f"Open-Meteo ERA5 Archive Daily Weather — {district_name}",
                source_url=OPEN_METEO_ARCHIVE_URL,
                licence="CC BY 4.0 (Copernicus ERA5 / Open-Meteo)",
                notes=f"{start_date}..{end_date} at ({lat:.4f}, {lng:.4f})",
            )
            return data
        except Exception:
            if not is_focus and attempt >= 1:
                return None
            time.sleep(3.0)
    return None


def _fetch_nasa_power_full(
    client: httpx.Client,
    lat: float,
    lng: float,
    start_ymd: str,
    end_ymd: str,
    cache_path: Path,
    *,
    key: str,
    district_name: str,
    refresh: bool = False,
) -> dict[str, dict[str, float]]:
    """Fetch NASA POWER daily PRECTOTCORR & T2M_MAX (2007-2024) with zero 429 rate-limit friction."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 1000 and not refresh:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "precip" in data and len(data["precip"]) > 3000:
            return data

    params = {
        "parameters": "PRECTOTCORR,T2M_MAX",
        "community": "RE",
        "longitude": round(lng, 4),
        "latitude": round(lat, 4),
        "start": start_ymd,
        "end": end_ymd,
        "format": "JSON",
    }
    for attempt in range(3):
        try:
            r = client.get(NASA_POWER_URL, params=params, timeout=35.0)
            r.raise_for_status()
            props = r.json().get("properties", {}).get("parameter", {})
            p_raw = props.get("PRECTOTCORR", {})
            t_raw = props.get("T2M_MAX", {})
            out = {
                "precip": {
                    f"{k[:4]}-{k[4:6]}-{k[6:8]}": round(float(v), 2)
                    for k, v in p_raw.items()
                    if v is not None and 0.0 <= float(v) <= 1500.0
                },
                "tmax": {
                    f"{k[:4]}-{k[4:6]}-{k[6:8]}": round(float(v), 2)
                    for k, v in t_raw.items()
                    if v is not None and -40.0 <= float(v) <= 60.0
                },
            }
            cache_path.write_text(json.dumps(out), encoding="utf-8")
            record_provenance(
                key,
                path=cache_path,
                source_name=f"NASA POWER Daily Meteorology — {district_name}",
                source_url=NASA_POWER_URL,
                licence="Public Domain (NASA Langley Research Center)",
                notes=f"{start_ymd}..{end_ymd} PRECTOTCORR & T2M_MAX",
            )
            return out
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return {"precip": {}, "tmax": {}}


def _try_extract_local_imd(
    imd_dir: Path,
    districts_gdf: gpd.GeoDataFrame,
    start_year: int,
    end_year: int,
) -> pd.DataFrame | None:
    grd_files = list(imd_dir.glob("*.grd"))
    if not grd_files:
        return None
    try:
        import imdlib as imd

        data = imd.open_data("rain", start_year, end_year, fn_format="yearwise", file_dir=str(imd_dir))
        ds = data.get_xarray()
        rain_da = ds["rain"]
        rain_da = rain_da.where((rain_da >= 0.0) & (rain_da <= 1500.0))
        rows: list[dict[str, Any]] = []
        for _, d in districts_gdf.iterrows():
            sub = rain_da.sel(lat=float(d["centroid_lat"]), lon=float(d["centroid_lng"]), method="nearest")
            s_df = sub.to_dataframe().reset_index()
            for _, r in s_df.iterrows():
                val = r.get("rain")
                rows.append(
                    {
                        "district_id": d["district_id"],
                        "date": str(r["time"])[:10],
                        "imd_rain_mm": None if pd.isna(val) else float(val),
                    }
                )
        return pd.DataFrame(rows)
    except Exception as exc:
        print(f"[Rainfall] Optional IMD .grd extraction skipped: {exc}")
        return None


def run_ingest_rainfall(*, refresh: bool = False) -> pd.DataFrame:
    cfg = load_ml_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / "rainfall"
    imd_dir = resolve_path(cfg["paths"]["raw_dir"]) / "imd"
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    imd_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    start_date = cfg["dates"]["weather_start"]
    end_date = cfg["dates"]["weather_end"]
    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")
    now_iso = UTC_NOW()

    all_records: list[dict[str, Any]] = []
    with httpx.Client(follow_redirects=True, headers={"User-Agent": "SURAKSHA-ML/1.0"}) as client:
        for idx, d in districts_gdf.iterrows():
            did = d["district_id"]
            dname = d["district"]
            clat = float(d["centroid_lat"])
            clng = float(d["centroid_lng"])
            is_focus = bool(d["is_focus"])

            # Always fetch NASA POWER (fast, unthrottled 2007-2024 daily series)
            nasa = _fetch_nasa_power_full(
                client,
                clat,
                clng,
                start_ymd,
                end_ymd,
                raw_dir / f"{did}_nasapower_full.json",
                key=f"rainfall_np_{did}",
                district_name=dname,
                refresh=refresh,
            )

            # Use Open-Meteo ERA5 when cached or non-throttled (especially focus districts)
            om = _fetch_open_meteo_daily(
                client,
                clat,
                clng,
                start_date,
                end_date,
                raw_dir / f"{did}_openmeteo.json",
                key=f"rainfall_om_{did}",
                district_name=dname,
                is_focus=is_focus,
                refresh=refresh,
            )

            om_by_date: dict[str, dict[str, Any]] = {}
            if om and "daily" in om:
                daily = om["daily"]
                times = daily.get("time") or []
                p_sum = daily.get("precipitation_sum") or []
                r_sum = daily.get("rain_sum") or []
                p_hrs = daily.get("precipitation_hours") or []
                t_max = daily.get("temperature_2m_max") or []
                et0 = daily.get("et0_fao_evapotranspiration") or []
                for i, t_str in enumerate(times):
                    om_by_date[str(t_str)[:10]] = {
                        "precip": p_sum[i] if i < len(p_sum) else None,
                        "rain": r_sum[i] if i < len(r_sum) else None,
                        "hours": p_hrs[i] if i < len(p_hrs) else None,
                        "tmax": t_max[i] if i < len(t_max) else None,
                        "et0": et0[i] if i < len(et0) else None,
                    }

            all_dates = sorted(set(nasa.get("precip", {}).keys()) | set(om_by_date.keys()))
            for dt_str in all_dates:
                om_row = om_by_date.get(dt_str)
                np_p = nasa.get("precip", {}).get(dt_str)
                np_t = nasa.get("tmax", {}).get(dt_str)

                if om_row and om_row["precip"] is not None:
                    precip_val = float(om_row["precip"])
                    rain_val = float(om_row["rain"]) if om_row["rain"] is not None else precip_val
                    hours_val = float(om_row["hours"]) if om_row["hours"] is not None else np.nan
                    tmax_val = float(om_row["tmax"]) if om_row["tmax"] is not None else (float(np_t) if np_t is not None else np.nan)
                    et0_val = float(om_row["et0"]) if om_row["et0"] is not None else np.nan
                    src = "Open-Meteo ERA5 + NASA POWER"
                else:
                    precip_val = float(np_p) if np_p is not None else np.nan
                    rain_val = precip_val
                    hours_val = np.nan
                    tmax_val = float(np_t) if np_t is not None else np.nan
                    et0_val = np.nan
                    src = "NASA POWER PRECTOTCORR"

                if precip_val < 0.0 or precip_val > 1500.0:
                    precip_val = np.nan

                all_records.append(
                    {
                        "district_id": did,
                        "district": dname,
                        "state": d["state"],
                        "region_group": d["region_group"],
                        "is_focus": is_focus,
                        "date": dt_str,
                        "precip_mm": precip_val,
                        "rain_mm": rain_val if (rain_val == rain_val and 0.0 <= rain_val <= 1500.0) else precip_val,
                        "precip_hours": hours_val if (hours_val == hours_val and 0.0 <= hours_val <= 24.0) else np.nan,
                        "temp_max_c": tmax_val,
                        "et0_mm": et0_val,
                        "nasa_power_mm": float(np_p) if np_p is not None else np.nan,
                        "source": src,
                        "download_date": now_iso,
                    }
                )
            if (idx + 1) % 5 == 0 or (idx + 1) == len(districts_gdf):
                print(f"[Rainfall] Processed {idx + 1}/{len(districts_gdf)} districts ({len(all_records)} rows)", flush=True)
            time.sleep(0.25)

    df = pd.DataFrame(all_records)
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["district_id", "date_dt"]).reset_index(drop=True)

    df["rain_missing_raw"] = df["precip_mm"].isna()
    df["precip_mm"] = (
        df.groupby("district_id")["precip_mm"]
        .transform(lambda s: s.interpolate(method="linear", limit=2, limit_area="inside"))
        .fillna(0.0)
    )
    df["rain_long_gap_flag"] = df["rain_missing_raw"] & (
        df.groupby("district_id")["rain_missing_raw"].transform(lambda s: s.rolling(3, min_periods=3).sum() >= 3)
    )
    df["rain_mm"] = df["rain_mm"].fillna(df["precip_mm"])

    imd_df = _try_extract_local_imd(
        imd_dir,
        districts_gdf,
        int(cfg["dates"]["nowcast_start_year"]),
        int(cfg["dates"]["nowcast_end_year"]),
    )
    if imd_df is not None and len(imd_df) > 0:
        df = df.merge(imd_df, on=["district_id", "date"], how="left")
    else:
        df["imd_rain_mm"] = np.nan

    df = df.drop(columns=["date_dt"])
    df.to_parquet(interim_dir / "rainfall_daily.parquet", index=False)
    print(f"[Rainfall] Saved {len(df)} district-day weather rows -> ml/data/interim/rainfall_daily.parquet")
    return df


if __name__ == "__main__":
    run_ingest_rainfall()
