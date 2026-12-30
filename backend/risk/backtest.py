"""
Honest time-split backtest of SURAKSHA's risk scoring model against real historical events
and Open-Meteo ERA5 archive rainfall (2013-2024), with zero temporal leakage.

Usage:
    cd backend
    python -m risk.backtest
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, settings
from app.db import SessionLocal
from app.models import DisasterEvent, District, HabitationCell
from pipeline.http_utils import haversine_km, utc_now_iso
from risk.scorer import compute_cell_risk

ARCHIVE_CACHE_PATH = RAW_DATA_DIR / "backtest_weather_archive.json"
BACKTEST_RESULTS_PATH = PROCESSED_DATA_DIR / "backtest_results.json"

HIGH_RISK_THRESHOLD = 65.0  # High (>=65) or Severe (>=80)


@dataclass
class BacktestEvent:
    id: str
    district: str
    district_id: str
    disaster_type: str  # "flood" | "landslide"
    event_date: str
    latitude: float | None
    longitude: float | None
    source: str
    label_note: str


# Benchmark events not yet in the 1967-2023 IFI / pre-2020 COOLR catalog
SUPPLEMENTAL_BENCHMARK_EVENTS: list[dict[str, Any]] = [
    {
        "id": "bench-mh-kolhapur-flood-2019-08-08",
        "district": "Kolhapur",
        "disaster_type": "flood",
        "event_date": "2019-08-08",
        "latitude": 16.6950,
        "longitude": 74.2220,
        "source": "Maharashtra SDMA / NDRF Panchganga Flood Debrief (2019)",
        "label_note": "Kolhapur Aug 2019 Flood Peak",
    },
    {
        "id": "bench-kl-wayanad-landslide-2024-07-30",
        "district": "Wayanad",
        "disaster_type": "landslide",
        "event_date": "2024-07-30",
        "latitude": 11.4914,
        "longitude": 76.1369,
        "source": "KSDMA / GSI Mundakkai–Chooralmala Landslide Report (Jul 2024)",
        "label_note": "Wayanad Jul 2024 (Mundakkai-Chooralmala)",
    },
]


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or len(raw) < 10:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _snap_grid(lat: float, lng: float) -> str:
    """Snap coordinate to ~10km (0.1 deg) Open-Meteo ERA5 archive grid key."""
    return f"{round(lat, 1):.1f},{round(lng, 1):.1f}"


def _load_weather_cache() -> dict[str, dict[str, float]]:
    if ARCHIVE_CACHE_PATH.exists():
        try:
            with open(ARCHIVE_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def _save_weather_cache(cache: dict[str, dict[str, float]]) -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARCHIVE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def _fetch_archive_grid_point(
    client: httpx.Client,
    lat: float,
    lng: float,
    start_date: str = "2013-01-01",
    end_date: str = "2024-08-31",
) -> dict[str, float]:
    params = {
        "latitude": lat,
        "longitude": lng,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum",
        "timezone": "Asia/Kolkata",
    }
    for attempt in range(4):
        resp = client.get(settings.open_meteo_archive_url, params=params, timeout=30.0)
        if resp.status_code == 429:
            time.sleep(2.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        daily = resp.json().get("daily") or {}
        times = daily.get("time") or []
        sums = daily.get("precipitation_sum") or []
        return {
            t: float(val) if val is not None else 0.0
            for t, val in zip(times, sums)
        }
    return {}


def _get_rainfall_before_date(
    cache: dict[str, dict[str, float]],
    grid_key: str,
    target_dt: date,
) -> tuple[float, float]:
    """Return (rain_24h_mm, rain_72h_mm) strictly from the 3 days before target_dt: D-3, D-2, D-1."""
    series = cache.get(grid_key, {})
    d1 = (target_dt - timedelta(days=1)).isoformat()
    d2 = (target_dt - timedelta(days=2)).isoformat()
    d3 = (target_dt - timedelta(days=3)).isoformat()
    r1 = float(series.get(d1, 0.0))
    r2 = float(series.get(d2, 0.0))
    r3 = float(series.get(d3, 0.0))
    return round(r1, 1), round(r1 + r2 + r3, 1)


def _clone_cell(c: HabitationCell) -> SimpleNamespace:
    return SimpleNamespace(
        id=c.id,
        district_id=c.district_id,
        district_name=c.district_name,
        name=c.name,
        latitude=c.latitude,
        longitude=c.longitude,
        slope_deg=c.slope_deg,
        elevation_m=c.elevation_m,
        river_distance_km=c.river_distance_km,
        density_per_sq_km=c.density_per_sq_km,
        events_within_5km=0,
        rain_24h_mm=None,
        rain_72h_mm=None,
        risk_score=0.0,
        risk_category="Low",
        risk_level="low",
        risk_factors_json=[],
    )


def _clone_district(d: District, rain_24h: float, rain_72h: float) -> SimpleNamespace:
    return SimpleNamespace(
        id=d.id,
        name=d.name,
        state=d.state,
        centroid_lat=d.centroid_lat,
        centroid_lng=d.centroid_lng,
        rain_24h_mm=rain_24h,
        rain_72h_mm=rain_72h,
    )


def _compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    total_pairs = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total_pairs, 4)


def _compute_group_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [s for s in samples if s["label"] == 1]
    negatives = [s for s in samples if s["label"] == 0]

    tp = sum(1 for s in positives if s["score"] >= HIGH_RISK_THRESHOLD)
    fn = len(positives) - tp
    fp = sum(1 for s in negatives if s["score"] >= HIGH_RISK_THRESHOLD)
    tn = len(negatives) - fp

    n_pos = len(positives)
    n_neg = len(negatives)

    hit_rate = round(tp / n_pos, 4) if n_pos > 0 else None
    false_alarm_rate = round(fp / n_neg, 4) if n_neg > 0 else None
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    if hit_rate is not None and (precision + hit_rate) > 0:
        f1 = round(2 * precision * hit_rate / (precision + hit_rate), 4)
    else:
        f1 = 0.0

    roc_auc = _compute_roc_auc(
        [s["score"] for s in positives],
        [s["score"] for s in negatives],
    )

    reliable = n_pos >= 10
    reliability_note = (
        f"Sufficient sample size (n={n_pos} events)"
        if reliable
        else f"Too few events to be reliable (n={n_pos} < 10)"
    )

    return {
        "eventCount": n_pos,
        "negativeCount": n_neg,
        "flaggedCount": tp,
        "hitRate": hit_rate,
        "falseAlarmRate": false_alarm_rate,
        "precision": precision,
        "f1": f1,
        "rocAuc": roc_auc,
        "confusionMatrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "reliable": reliable,
        "reliabilityNote": reliability_note,
    }


def run_backtest(db: Session, *, refresh_weather: bool = False) -> dict[str, Any]:
    districts = db.query(District).all()
    district_by_name = {d.name: d for d in districts}
    cells_by_district: dict[str, list[HabitationCell]] = {}
    centroid_cell_by_district: dict[str, HabitationCell] = {}

    for d in districts:
        d_cells = db.query(HabitationCell).filter(HabitationCell.district_id == d.id).all()
        cells_by_district[d.name] = d_cells
        if d_cells:
            centroid_cell_by_district[d.name] = min(
                d_cells,
                key=lambda c: haversine_km(c.latitude, c.longitude, d.centroid_lat, d.centroid_lng),
            )

    all_db_events = db.query(DisasterEvent).all()
    events_by_district: dict[str, list[DisasterEvent]] = {d.name: [] for d in districts}
    for ev in all_db_events:
        if ev.district in events_by_district:
            events_by_district[ev.district].append(ev)

    # 1. Assemble positive test set:
    #    - All IITD floods & NASA/GSI landslides from 2015-01-01 onwards
    #    - Plus Rudraprayag / Kedarnath Jun 2013 events
    #    - Plus documented Kolhapur Aug 2019 flood & Wayanad Jul 2024 Mundakkai-Chooralmala landslide
    test_events: list[BacktestEvent] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    for ev in all_db_events:
        if ev.district not in district_by_name:
            continue
        dt = _parse_iso_date(ev.event_date)
        if dt is None:
            continue
        is_2015_plus = dt >= date(2015, 1, 1)
        is_kedarnath_2013 = ev.district == "Rudraprayag" and date(2013, 6, 1) <= dt <= date(2013, 6, 30)
        if not (is_2015_plus or is_kedarnath_2013):
            continue

        coord_sig = (
            f"{round(ev.latitude, 3)},{round(ev.longitude, 3)}"
            if ev.latitude is not None and ev.longitude is not None
            else "centroid"
        )
        dedup_key = (ev.district, ev.disaster_type, dt.isoformat(), coord_sig)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        test_events.append(
            BacktestEvent(
                id=ev.id,
                district=ev.district,
                district_id=district_by_name[ev.district].id,
                disaster_type=ev.disaster_type,
                event_date=dt.isoformat(),
                latitude=ev.latitude,
                longitude=ev.longitude,
                source=ev.source or "Historical Catalog",
                label_note="Kedarnath Jun 2013" if is_kedarnath_2013 else "Catalog >= 2015",
            )
        )

    for bench in SUPPLEMENTAL_BENCHMARK_EVENTS:
        dist_name = bench["district"]
        dedup_key = (
            dist_name,
            bench["disaster_type"],
            bench["event_date"],
            f"{round(bench['latitude'], 3)},{round(bench['longitude'], 3)}",
        )
        if dedup_key not in seen_keys and dist_name in district_by_name:
            seen_keys.add(dedup_key)
            test_events.append(
                BacktestEvent(
                    id=bench["id"],
                    district=dist_name,
                    district_id=district_by_name[dist_name].id,
                    disaster_type=bench["disaster_type"],
                    event_date=bench["event_date"],
                    latitude=bench["latitude"],
                    longitude=bench["longitude"],
                    source=bench["source"],
                    label_note=bench["label_note"],
                )
            )

    test_events.sort(key=lambda e: (e.event_date, e.district, e.id))

    # 2. Match each positive event to its target habitation cell
    positive_targets: list[tuple[BacktestEvent, HabitationCell, str]] = []
    for ev in test_events:
        d_cells = cells_by_district.get(ev.district, [])
        if not d_cells:
            continue
        if ev.latitude is not None and ev.longitude is not None:
            target_cell = min(
                d_cells,
                key=lambda c: haversine_km(c.latitude, c.longitude, ev.latitude, ev.longitude),
            )
            match_method = "nearest_cell"
        else:
            target_cell = centroid_cell_by_district[ev.district]
            match_method = "district_centroid_cell"
        positive_targets.append((ev, target_cell, match_method))

    # 3. Sample equal number of negatives cleanly (no recorded event within +/- 14 days in district)
    rng = random.Random(42)
    event_dates_by_district: dict[str, list[date]] = {d.name: [] for d in districts}
    for ev in all_db_events:
        dt = _parse_iso_date(ev.event_date)
        if dt and ev.district in event_dates_by_district:
            event_dates_by_district[ev.district].append(dt)
    for bench in SUPPLEMENTAL_BENCHMARK_EVENTS:
        dt = _parse_iso_date(bench["event_date"])
        if dt and bench["district"] in event_dates_by_district:
            event_dates_by_district[bench["district"]].append(dt)

    start_ord = date(2015, 1, 1).toordinal()
    end_ord = date(2024, 8, 15).toordinal()

    negative_targets: list[tuple[str, str, str, HabitationCell, str]] = []
    for pos_ev, _, _ in positive_targets:
        d_cells = cells_by_district[pos_ev.district]
        dist_event_dts = event_dates_by_district[pos_ev.district]
        chosen_date: date | None = None
        for _ in range(500):
            cand = date.fromordinal(rng.randint(start_ord, end_ord))
            if all(abs((cand - ed).days) > 14 for ed in dist_event_dts):
                chosen_date = cand
                break
        if chosen_date is None:
            chosen_date = date(2018, 2, 10)
        rand_cell = rng.choice(d_cells)
        negative_targets.append(
            (
                pos_ev.district,
                pos_ev.district_id,
                pos_ev.disaster_type,
                rand_cell,
                chosen_date.isoformat(),
            )
        )

    # 4. Gather all unique ~10km (0.1 deg) coordinates needing Open-Meteo archive rainfall
    cache = {} if refresh_weather else _load_weather_cache()
    needed_grid_coords: dict[str, tuple[float, float]] = {}
    for _, cell, _ in positive_targets:
        gk = _snap_grid(cell.latitude, cell.longitude)
        needed_grid_coords.setdefault(gk, (round(cell.latitude, 1), round(cell.longitude, 1)))
    for _, _, _, cell, _ in negative_targets:
        gk = _snap_grid(cell.latitude, cell.longitude)
        needed_grid_coords.setdefault(gk, (round(cell.latitude, 1), round(cell.longitude, 1)))

    missing_keys = [gk for gk in needed_grid_coords if gk not in cache]
    if missing_keys:
        print(f"[Backtest] Fetching Open-Meteo ERA5 archive for {len(missing_keys)} ~10km grid points...", flush=True)
        with httpx.Client(follow_redirects=True) as client:
            for idx, gk in enumerate(missing_keys, 1):
                glat, glng = needed_grid_coords[gk]
                series = _fetch_archive_grid_point(client, glat, glng)
                cache[gk] = series
                if idx % 10 == 0 or idx == len(missing_keys):
                    print(f"  Fetched {idx}/{len(missing_keys)} grid points", flush=True)
                    _save_weather_cache(cache)
                time.sleep(0.25)
        _save_weather_cache(cache)

    # 5. Evaluate POSITIVES with strict time-split (only events strictly BEFORE event_date)
    evaluated_samples: list[dict[str, Any]] = []
    benchmark_details: list[dict[str, Any]] = []

    for ev, cell, match_method in positive_targets:
        dt = date.fromisoformat(ev.event_date)
        gk = _snap_grid(cell.latitude, cell.longitude)
        r24, r72 = _get_rainfall_before_date(cache, gk, dt)

        # Strictly exclude this event and all events on or after event_date
        prior_events = [
            pe
            for pe in events_by_district[ev.district]
            if pe.id != ev.id and pe.event_date and pe.event_date[:10] < ev.event_date
        ]

        cell_clone = _clone_cell(cell)
        dist_clone = _clone_district(district_by_name[ev.district], r24, r72)
        result = compute_cell_risk(cell_clone, dist_clone, prior_events)

        sample = {
            "label": 1,
            "eventId": ev.id,
            "district": ev.district,
            "hazard": ev.disaster_type,
            "date": ev.event_date,
            "cellId": cell.id,
            "cellName": cell.name,
            "matchMethod": match_method,
            "rain24hMm": r24,
            "rain72hMm": r72,
            "priorDistrictEvents": len(prior_events),
            "priorEventsWithin5km": cell_clone.events_within_5km,
            "score": result["score"],
            "level": result["level"],
            "flagged": result["score"] >= HIGH_RISK_THRESHOLD,
        }
        evaluated_samples.append(sample)

        # Track landmark benchmark events for detailed reporting
        is_landmark = (
            (ev.district == "Kodagu" and ev.event_date.startswith("2018-08"))
            or (ev.district == "Kolhapur" and (ev.event_date.startswith("2019-08") or ev.event_date.startswith("2021-07")))
            or (ev.district == "Wayanad" and ev.event_date == "2024-07-30")
            or (ev.district == "Rudraprayag" and ev.event_date.startswith("2013-06"))
        )
        if is_landmark:
            benchmark_details.append(
                {
                    "id": ev.id,
                    "district": ev.district,
                    "hazard": ev.disaster_type,
                    "date": ev.event_date,
                    "cellName": cell.name,
                    "score": result["score"],
                    "level": result["level"],
                    "flagged": sample["flagged"],
                    "rain72hMm": r72,
                }
            )

    # 6. Evaluate NEGATIVES with exact same time-split pipeline
    for dist_name, _, hazard_type, cell, neg_date_str in negative_targets:
        dt = date.fromisoformat(neg_date_str)
        gk = _snap_grid(cell.latitude, cell.longitude)
        r24, r72 = _get_rainfall_before_date(cache, gk, dt)

        prior_events = [
            pe
            for pe in events_by_district[dist_name]
            if pe.event_date and pe.event_date[:10] < neg_date_str
        ]

        cell_clone = _clone_cell(cell)
        dist_clone = _clone_district(district_by_name[dist_name], r24, r72)
        result = compute_cell_risk(cell_clone, dist_clone, prior_events)

        evaluated_samples.append(
            {
                "label": 0,
                "eventId": None,
                "district": dist_name,
                "hazard": hazard_type,
                "date": neg_date_str,
                "cellId": cell.id,
                "cellName": cell.name,
                "matchMethod": "random_negative",
                "rain24hMm": r24,
                "rain72hMm": r72,
                "priorDistrictEvents": len(prior_events),
                "priorEventsWithin5km": cell_clone.events_within_5km,
                "score": result["score"],
                "level": result["level"],
                "flagged": result["score"] >= HIGH_RISK_THRESHOLD,
            }
        )

    # 7. Aggregate metrics overall, per hazard, and per district
    overall = _compute_group_metrics(evaluated_samples)

    by_hazard = {}
    for hz in ("flood", "landslide"):
        hz_samples = [s for s in evaluated_samples if s["hazard"] == hz]
        by_hazard[hz] = _compute_group_metrics(hz_samples)

    by_district = {}
    for d in sorted(districts, key=lambda x: x.name):
        d_samples = [s for s in evaluated_samples if s["district"] == d.name]
        by_district[d.name] = _compute_group_metrics(d_samples)

    by_district_hazard = {}
    for d in sorted(districts, key=lambda x: x.name):
        for hz in ("flood", "landslide"):
            dh_samples = [
                s
                for s in evaluated_samples
                if s["district"] == d.name and s["hazard"] == hz
            ]
            if dh_samples:
                by_district_hazard[f"{d.name} ({hz})"] = _compute_group_metrics(dh_samples)

    pos_dates = [s["date"] for s in evaluated_samples if s["label"] == 1]

    payload = {
        "generatedAt": utc_now_iso(),
        "testPeriod": {
            "start": min(pos_dates) if pos_dates else "2013-06-14",
            "end": max(pos_dates) if pos_dates else "2024-07-30",
            "description": "2015–2024 catalog events across 4 focus districts + Kedarnath Jun 2013, Kolhapur Aug 2019 & Wayanad Jul 2024 benchmarks",
        },
        "threshold": HIGH_RISK_THRESHOLD,
        "method": (
            "Strict time-split retrospective evaluation (zero future leakage). "
            "For each historical event on date D, all events on or after D are excluded from history features, "
            "and 24h / 72h rainfall is drawn from Open-Meteo ERA5 archive for days D-3 through D-1 (~10 km grid). "
            "Landslides and localized benchmarks map to their nearest habitation cell; district-level IITD floods map "
            "to the district centroid cell. Equal numbers of non-event negatives are sampled randomly per district (>14 days from any event)."
        ),
        "limitations": [
            "Reported disaster catalogs are incomplete (especially localized slopes and smaller post-2019 floods).",
            "Event coordinates are often approximate (accurate to a few km), while IITD flood rows carry district-level granularity only.",
            "Open-Meteo ERA5 reanalysis uses a ~10 km grid, smoothing intense localized cloudburst cells (e.g. Kedarnath or Chooralmala hillslopes).",
            "Population density and DEM slope reflect modern static baselines rather than historical land-cover change.",
        ],
        "overall": overall,
        "byHazard": by_hazard,
        "byDistrict": by_district,
        "byDistrictHazard": by_district_hazard,
        "landmarkEvents": benchmark_details,
    }

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(BACKTEST_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    with SessionLocal() as session:
        res = run_backtest(session)
        print(json.dumps({
            "overall": res["overall"],
            "byHazard": res["byHazard"],
            "byDistrict": res["byDistrict"],
            "landmarkCount": len(res["landmarkEvents"]),
        }, indent=2))
