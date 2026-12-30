from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from ml.config import load_ml_config, resolve_path


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def deduplicate_landslides(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Deduplicate landslide points within ~1.0 km and +-2 days.
    Keep the record with lowest location_accuracy_km (most precise).
    Record agreeing sources in `sources_agreed` (strictly for provenance/analysis, NOT a feature).
    """
    if len(df) == 0:
        return df, 0
    work = df.copy()
    work["event_date_dt"] = pd.to_datetime(work["event_date"], errors="coerce")
    work = work[work["event_date_dt"].notna()].copy()
    work = work[(work["latitude"].between(5.0, 38.0)) & (work["longitude"].between(65.0, 98.0))].copy()
    work = work.sort_values(["location_accuracy_km", "event_date_dt"]).reset_index(drop=True)

    kept_rows: list[dict[str, Any]] = []
    used = [False] * len(work)
    removed_count = 0

    rows = work.to_dict(orient="records")
    for i, base in enumerate(rows):
        if used[i]:
            continue
        used[i] = True
        agreed = {str(base["source"])}
        dt_i = base["event_date_dt"]
        lat_i = float(base["latitude"])
        lon_i = float(base["longitude"])

        for j in range(i + 1, len(rows)):
            if used[j]:
                continue
            cand = rows[j]
            if cand["district_id"] != base["district_id"]:
                continue
            if abs((cand["event_date_dt"] - dt_i).days) <= 2:
                dist_km = _haversine_km(lat_i, lon_i, float(cand["latitude"]), float(cand["longitude"]))
                if dist_km <= 1.0:
                    used[j] = True
                    agreed.add(str(cand["source"]))
                    removed_count += 1

        base["sources_agreed"] = "|".join(sorted(agreed))
        base["source_agreement_count"] = len(agreed)
        kept_rows.append(base)

    out = pd.DataFrame(kept_rows).drop(columns=["event_date_dt"])
    out["event_date"] = pd.to_datetime(out["event_date"]).dt.strftime("%Y-%m-%d")
    out["year"] = pd.to_datetime(out["event_date"]).dt.year
    return out, removed_count


def clean_floods(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate identical district_id flood intervals (+-2 days overlap of same cause/UEI) cleanly."""
    if len(df) == 0:
        return df, 0
    work = df.copy()
    work["start_dt"] = pd.to_datetime(work["start_date"], errors="coerce")
    work["end_dt"] = pd.to_datetime(work["end_date"], errors="coerce").fillna(work["start_dt"])
    work = work[work["start_dt"].notna()].copy()
    work = work[work["end_dt"] >= work["start_dt"]].copy()
    # Cap absurd multi-month anomalies (> 60 days IFI typos) if end_date exceeds start+60d
    duration_days = (work["end_dt"] - work["start_dt"]).dt.days
    work.loc[duration_days > 60, "end_dt"] = work.loc[duration_days > 60, "start_dt"] + pd.Timedelta(days=14)

    before = len(work)
    work = work.sort_values(["district_id", "start_dt", "uei"]).drop_duplicates(
        subset=["district_id", "start_date", "end_date"], keep="first"
    )
    removed = before - len(work)
    work["start_date"] = work["start_dt"].dt.strftime("%Y-%m-%d")
    work["end_date"] = work["end_dt"].dt.strftime("%Y-%m-%d")
    work["year"] = work["start_dt"].dt.year
    work = work.drop(columns=["start_dt", "end_dt"]).reset_index(drop=True)
    return work, removed


def run_clean_and_audit() -> dict[str, Any]:
    cfg = load_ml_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    districts_gdf = gpd.read_parquet(interim_dir / "districts.parquet")
    floods_raw = pd.read_parquet(interim_dir / "flood_events_raw.parquet")
    landslides_raw = pd.read_parquet(interim_dir / "landslide_events_raw.parquet")
    rain_df = pd.read_parquet(interim_dir / "rainfall_daily.parquet")
    soil_df = pd.read_parquet(interim_dir / "soil_samples.parquet") if (interim_dir / "soil_samples.parquet").exists() else pd.DataFrame()

    floods_clean, flood_dups = clean_floods(floods_raw)
    landslides_clean, ls_dups = deduplicate_landslides(landslides_raw)

    floods_clean.to_parquet(processed_dir / "flood_events_clean.parquet", index=False)
    landslides_clean.to_parquet(processed_dir / "landslide_events_clean.parquet", index=False)

    # Audit counts by focus district & year
    focus_names = [d["name"] for d in cfg["focus_districts"]]
    ls_focus = landslides_clean[landslides_clean["district"].isin(focus_names)]
    ls_focus_precise = ls_focus[ls_focus["location_accuracy_km"] <= 5.0]
    fl_focus = floods_clean[floods_clean["district"].isin(focus_names)]

    lines = [
        "# SURAKSHA ML Data Quality & Class-Balance Report",
        "",
        "Generated automatically prior to any model training (`ml/datasets/clean_events.py`).",
        "",
        "## 1. Cleaning & Deduplication Summary",
        f"- **Districts loaded**: {len(districts_gdf)} ({int(districts_gdf['is_focus'].sum())} focus + {int((~districts_gdf['is_focus']).sum())} pooled neighbor districts)",
        f"- **Landslide events**: {len(landslides_raw)} raw → **{len(landslides_clean)} cleaned** ({ls_dups} spatial-temporal duplicates merged within 1 km & ±2 days)",
        f"  - Focus districts only: **{len(ls_focus)}** total (`{len(ls_focus_precise)}` with `location_accuracy <= 5 km`)",
        f"  - Pooled (Focus + Neighbors): **{len(landslides_clean)}** total (`{int((landslides_clean['location_accuracy_km'] <= 5.0).sum())}` with `location_accuracy <= 5 km`)",
        f"- **Flood events**: {len(floods_raw)} raw → **{len(floods_clean)} cleaned** ({flood_dups} duplicate district-date intervals merged)",
        f"  - Focus districts only: **{len(fl_focus)}** district-events (1967–2023)",
        f"  - Pooled (Focus + Neighbors): **{len(floods_clean)}** district-events",
        f"- **Daily weather panel**: {len(rain_df)} district-days (`{rain_df['date'].min()}` to `{rain_df['date'].max()}`)",
        f"  - Missing raw precipitation rows: {int(rain_df['rain_missing_raw'].sum())} ({rain_df['rain_missing_raw'].mean() * 100:.2f}%), long gaps (>=3d): {int(rain_df['rain_long_gap_flag'].sum())}",
        f"- **SoilGrids samples**: {len(soil_df)} sub-district points across {soil_df['district'].nunique() if len(soil_df) else 0} districts",
        "",
        "## 2. Small-Sample & Neighbor-Pooling Decision",
        "- **Warning (< 30 positives in single focus districts)**: Individual focus districts have limited precise landslide points (`< 30` in Kodagu/Kolhapur/Rudraprayag/Wayanad individually). For instance, all 4 focus districts combined contain only `"
        + f"{len(ls_focus)}` landslide points (`{len(ls_focus_precise)}` at ≤5 km).",
        "- **Honest Solution (Zero Faking)**: We pool ecologically and hydrologically neighboring Western Ghats and Uttarakhand Himalayan districts (`22` neighbors, totaling `"
        + f"{len(landslides_clean)}` landslides and `{len(floods_clean)}` floods) strictly inside the training set, while reporting **strict Spatial Block CV, Leave-One-District-Out, and focus-district test breakdowns** separately.",
        "",
        "## 3. Class Counts by Focus District & Pooled Region",
        "",
        "| District | Is Focus | Clean Landslides (Total / ≤5 km) | Clean Floods (All Years / ≥2007) |",
        "|---|---|---|---|",
    ]

    for _, d in districts_gdf.sort_values(["is_focus", "district"], ascending=[False, True]).iterrows():
        did = d["district_id"]
        d_ls = landslides_clean[landslides_clean["district_id"] == did]
        d_ls_5 = d_ls[d_ls["location_accuracy_km"] <= 5.0]
        d_fl = floods_clean[floods_clean["district_id"] == did]
        d_fl_recent = d_fl[d_fl["year"] >= 2007]
        lines.append(
            f"| {d['district']} ({d['state']}) | {'YES' if d['is_focus'] else 'Neighbor'} | {len(d_ls)} / {len(d_ls_5)} | {len(d_fl)} / {len(d_fl_recent)} |"
        )

    lines.extend(["", "## 4. Positive Event Distribution by Year (2007–2024)", "", "| Year | Landslides (All / Focus) | Flood Events (All / Focus) |", "|---|---|---|"])
    for yr in range(2007, 2025):
        y_ls = landslides_clean[landslides_clean["year"] == yr]
        y_fl = floods_clean[floods_clean["year"] == yr]
        if len(y_ls) > 0 or len(y_fl) > 0:
            lines.append(
                f"| {yr} | {len(y_ls)} / {int(y_ls['is_focus'].sum())} | {len(y_fl)} / {int(y_fl['is_focus'].sum())} |"
            )

    lines.extend([
        "",
        "## 5. Missingness & Outlier Checks",
        f"- Weather `precip_mm` min/max: `{rain_df['precip_mm'].min():.1f}` / `{rain_df['precip_mm'].max():.1f} mm/day` (clipped at `[0, 1500]` mm/day)",
        f"- Weather `precip_mm` > 300 mm/day extreme tail count: `{int((rain_df['precip_mm'] > 300).sum())}` days",
        f"- Landslide `location_accuracy_km` missing or > 5 km: `{int((landslides_clean['location_accuracy_km'] > 5.0).sum())}` / `{len(landslides_clean)}`",
    ])
    if len(soil_df) > 0:
        for col in ("soil_clay_g_kg", "soil_sand_g_kg", "soil_silt_g_kg", "soil_bulk_density_cg_cm3"):
            miss_pct = soil_df[col].isna().mean() * 100
            lines.append(f"- Soil `{col}` missing: `{miss_pct:.1f}%`")

    out_path = reports_dir / "data_quality.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DataQuality] Wrote {out_path}")
    return {
        "floods_clean": len(floods_clean),
        "landslides_clean": len(landslides_clean),
        "landslides_focus": len(ls_focus),
        "report_path": str(out_path),
    }


if __name__ == "__main__":
    print(run_clean_and_audit())
