import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import tifffile
from shapely.geometry import Point, shape
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, settings
from app.db import Base, SessionLocal, engine
from app.models import District, HabitationCell, PopulationCell, Shelter
from pipeline.constants import WORLDPOP_1KM_URL
from pipeline.http_utils import download_file, haversine_km, upsert_data_source, utc_now_iso, write_geojson


def _tiff_lzw_decode(data: bytes) -> bytes:
    """Pure-Python TIFF LZW decoder (MSB-first variable-width 9..12-bit codes)."""
    CLEAR_CODE = 256
    EOI_CODE = 257
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    code_size = 9
    bit_buf = 0
    bit_count = 0
    pos = 0
    n = len(data)
    out = bytearray()
    prev: bytes | None = None

    while True:
        while bit_count < code_size:
            if pos >= n:
                return bytes(out)
            bit_buf = (bit_buf << 8) | data[pos]
            pos += 1
            bit_count += 8
        bit_count -= code_size
        code = (bit_buf >> bit_count) & ((1 << code_size) - 1)

        if code == EOI_CODE:
            break
        if code == CLEAR_CODE:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            code_size = 9
            prev = None
            continue

        if code < len(table):
            entry = table[code]
        elif code == len(table) and prev is not None:
            entry = prev + prev[:1]
        else:
            raise ValueError(f"Invalid TIFF LZW code {code} (table size {len(table)})")

        out.extend(entry)
        if prev is not None and len(table) < 4096:
            table.append(prev + entry[:1])
            n_tbl = len(table)
            if n_tbl == 511:
                code_size = 10
            elif n_tbl == 1023:
                code_size = 11
            elif n_tbl == 2047:
                code_size = 12
        prev = entry

    return bytes(out)


def _read_worldpop_grid(tif_path: Path) -> tuple[np.ndarray, float, float, float, float, float]:
    """Read the WorldPop GeoTIFF with rasterio, falling back to Pillow if needed."""
    try:
        import rasterio  # type: ignore

        with rasterio.open(tif_path) as src:
            arr = src.read(1).astype(np.float64)
            transform = src.transform
            nodata = float(src.nodata) if src.nodata is not None else -99999.0
            return (
                arr,
                float(transform.c),
                float(transform.f),
                float(transform.a),
                float(abs(transform.e)),
                nodata,
            )
    except Exception as rasterio_error:
        # Rasterio may be unavailable where its native DLLs are blocked.
        # Pillow decodes this WorldPop TIFF without imagecodecs' LZW extension.
        print(f"Rasterio unavailable; using Pillow TIFF reader ({rasterio_error})")

        from PIL import Image

        with tifffile.TiffFile(str(tif_path)) as tif:
            page = tif.pages[0]
            with Image.open(tif_path) as image:
                arr = np.asarray(image).astype(np.float64)

            tags = page.tags
            tie = tags["ModelTiepointTag"].value
            scale = tags["ModelPixelScaleTag"].value
            nodata_tag = tags.get("GDAL_NODATA")

            nodata = (
                float(nodata_tag.value.strip("\\x00"))
                if nodata_tag is not None
                else -99999.0
            )
            origin_x = float(tie[3])
            origin_y = float(tie[4])
            px_w = float(scale[0])
            px_h = float(scale[1])

            return arr, origin_x, origin_y, px_w, px_h, nodata
def _batch_elevations(coords: list[tuple[float, float]]) -> list[float | None]:
    """Fetch elevations, retry missing cache entries, and preserve valid results."""
    import time

    if not coords:
        return []

    cache_path = RAW_DATA_DIR / "worldpop" / "elevation_cache.json"
    cache: dict[str, float | None] = {}

    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = loaded
        except (OSError, ValueError, TypeError):
            cache = {}

    def _key(lat: float, lng: float) -> str:
        return f"{lat:.4f},{lng:.4f}"

    missing_coords: list[tuple[float, float]] = []
    seen_missing: set[str] = set()

    for lat, lng in coords:
        key = _key(lat, lng)
        value = cache.get(key)

        if (
            key not in seen_missing
            and (
                key not in cache
                or value is None
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            )
        ):
            missing_coords.append((lat, lng))
            seen_missing.add(key)

    if missing_coords:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        total_batches = (len(missing_coords) + 99) // 100

        with httpx.Client(
            follow_redirects=True,
            timeout=60.0
        ) as client:

            for i in range(0, len(missing_coords), 100):
                chunk = missing_coords[i:i + 100]
                batch_number = i // 100 + 1

                lats = ",".join(f"{lat:.5f}" for lat, _ in chunk)
                lngs = ",".join(f"{lng:.5f}" for _, lng in chunk)

                successful = False

                for attempt in range(6):
                    try:
                        response = client.get(
                            settings.open_meteo_elevation_url,
                            params={
                                "latitude": lats,
                                "longitude": lngs,
                            },
                        )
                        response.raise_for_status()

                        elevations = response.json().get("elevation")

                        if not isinstance(elevations, list):
                            raise ValueError("Invalid elevation response")

                        if len(elevations) != len(chunk):
                            raise ValueError(
                                f"Expected {len(chunk)} elevations, "
                                f"received {len(elevations)}"
                            )

                        for (lat, lng), value in zip(chunk, elevations):
                            key = _key(lat, lng)

                            if (
                                isinstance(value, (int, float))
                                and math.isfinite(float(value))
                            ):
                                cache[key] = round(float(value), 1)
                            else:
                                cache.pop(key, None)

                        successful = True
                        break

                    except Exception as exc:
                        wait = min(2 ** attempt, 30)
                        print(
                            f"Elevation batch {batch_number} "
                            f"attempt {attempt + 1}/6 failed: {exc}"
                        )
                        time.sleep(wait)

                cache_path.write_text(
                    json.dumps(cache),
                    encoding="utf-8",
                )

                if not successful:
                    print(
                        f"WARNING: Batch {batch_number}/{total_batches} "
                        "failed. Coordinates remain retryable."
                    )
                else:
                    print(
                        f"Elevation batch {batch_number}/{total_batches} "
                        f"completed ({len(cache)} valid cached coordinates)"
                    )

                time.sleep(0.5)

    return [cache.get(_key(lat, lng)) for lat, lng in coords]


def _load_river_sample_points() -> list[tuple[float, float]]:
    river_path = PROCESSED_DATA_DIR / "rivers_focus.geojson"
    if not river_path.exists():
        return []
    data = json.loads(river_path.read_text(encoding="utf-8"))
    pts: list[tuple[float, float]] = []
    for feat in data.get("features", []):
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        for idx, c in enumerate(coords):
            if idx % 3 == 0 and len(c) >= 2:
                pts.append((float(c[1]), float(c[0])))
    return pts


def _nearest_river_km(lat: float, lng: float, river_pts: list[tuple[float, float]]) -> float | None:
    if not river_pts:
        return None
    best = min(haversine_km(lat, lng, rlat, rlng) for rlat, rlng in river_pts)
    return round(best, 2)


def run_fetch_terrain_population(db: Session, *, refresh: bool = False) -> dict[str, Any]:
    districts = db.query(District).all()
    if not districts:
        raise RuntimeError("No districts found in DB. Run fetch_boundaries first.")

    raw_wp_path = RAW_DATA_DIR / "worldpop" / "ind_ppp_2020_1km_Aggregated_UNadj.tif"
    download_file(WORLDPOP_1KM_URL, raw_wp_path, refresh=refresh, timeout=180.0)

    arr, origin_x, origin_y, px_w, px_h, nodata = _read_worldpop_grid(raw_wp_path)
    nrows, ncols = arr.shape
    now_iso = utc_now_iso()

    # Clear old grid_cell and population pixel rows; keep OSM settlements.
    db.execute(delete(HabitationCell).where(HabitationCell.cell_type == "grid_cell"))
    db.execute(delete(PopulationCell))
    river_pts = _load_river_sample_points()

    summary: dict[str, Any] = {}
    grid_features: list[dict[str, Any]] = []

    for district in districts:
        poly = shape(district.geometry_json)
        minx, miny, maxx, maxy = poly.bounds

        c0 = max(0, int((minx - origin_x) / px_w))
        c1 = min(ncols - 1, int((maxx - origin_x) / px_w) + 1)
        r0 = max(0, int((origin_y - maxy) / px_h))
        r1 = min(nrows - 1, int((origin_y - miny) / px_h) + 1)

        total_pop = 0.0
        valid_cells: list[tuple[float, float, float]] = []

        for r in range(r0, r1 + 1):
            lat_c = origin_y - (r + 0.5) * px_h
            for c in range(c0, c1 + 1):
                val = float(arr[r, c])
                if val <= 0 or abs(val - nodata) < 1e-3 or math.isnan(val):
                    continue
                lng_c = origin_x + (c + 0.5) * px_w
                if poly.contains(Point(lng_c, lat_c)):
                    total_pop += val
                    valid_cells.append((lat_c, lng_c, val))

        pop_int = int(round(total_pop))
        district.population = pop_int
        district.density_per_sq_km = (
            round(pop_int / max(1.0, district.area_sq_km or 1.0), 1)
            if district.area_sq_km
            else None
        )
        district.population_source = "WorldPop 2020 1km UN-Adjusted (ind_ppp_2020_1km_Aggregated_UNadj.tif)"

        # Persist every valid WorldPop pixel in the separate population allocation layer.
        # Keep these records separate from HabitationCell to avoid changing existing
        # risk-scoring and settlement calculations.
        population_rows: list[PopulationCell] = []
        for pixel_idx, (plat, plng, ppop) in enumerate(valid_cells):
            population_rows.append(
                PopulationCell(
                    id=f"wp-pop-{district.id}-{pixel_idx}",
                    district_id=district.id,
                    district_name=district.name,
                    state=district.state,
                    latitude=round(plat, 6),
                    longitude=round(plng, 6),
                    population=max(0.0, float(ppop)),
                    source="WorldPop 2020 1km UNadj",
                    data_timestamp=now_iso,
                )
            )
        if population_rows:
            db.add_all(population_rows)

        # Sample up to 16 evenly spaced high-population grid cells per district for sub-district hazard resolution
        valid_cells.sort(key=lambda x: x[2], reverse=True)
        selected_grid = valid_cells[:16]
        for idx, (glat, glng, gpop) in enumerate(selected_grid):
            cell_id = f"wp-cell-{district.id}-{idx}"
            cell = HabitationCell(
                id=cell_id,
                district_id=district.id,
                district_name=district.name,
                state=district.state,
                name=f"{district.name} Grid Sector {idx + 1}",
                cell_type="grid_cell",
                latitude=round(glat, 5),
                longitude=round(glng, 5),
                population=max(1, int(round(gpop))),
                households=max(1, int(round(gpop / 4.2))),
                density_per_sq_km=round(gpop, 1),
                river_distance_km=_nearest_river_km(glat, glng, river_pts),
                source="WorldPop 2020 1km UNadj",
                data_timestamp=now_iso,
            )
            db.add(cell)

        # Assign WorldPop pixel population to OSM settlements lacking OSM population tag
        settlements = (
            db.query(HabitationCell)
            .filter(HabitationCell.district_id == district.id, HabitationCell.cell_type == "settlement")
            .all()
        )
        for st in settlements:
            r_idx = int((origin_y - st.latitude) / px_h)
            c_idx = int((st.longitude - origin_x) / px_w)
            if 0 <= r_idx < nrows and 0 <= c_idx < ncols:
                px_val = float(arr[r_idx, c_idx])
                if px_val > 0 and abs(px_val - nodata) > 1e-3 and not math.isnan(px_val):
                    if st.population is None:
                        st.population = max(25, int(round(px_val)))
                        st.households = max(5, int(round(st.population / 4.2)))
                    st.density_per_sq_km = round(px_val, 1)
            st.river_distance_km = _nearest_river_km(st.latitude, st.longitude, river_pts)

        summary[district.id] = {
            "district": district.name,
            "population": pop_int,
            "densityPerSqKm": district.density_per_sq_km,
            "worldpopCells": len(valid_cells),
        }

    db.flush()

    # Batch query Copernicus DEM elevation + 220m offset neighbors to compute real local slope (degrees)
    all_cells = db.query(HabitationCell).all()
    all_shelters = db.query(Shelter).all()

    offset_deg = 0.002  # ~222m
    query_pts: list[tuple[float, float]] = []
    for cell in all_cells:
        query_pts.append((cell.latitude, cell.longitude))
        query_pts.append((cell.latitude + offset_deg, cell.longitude))
        query_pts.append((cell.latitude, cell.longitude + offset_deg))

    elev_values = _batch_elevations(query_pts)
    run_m = 222.0

    by_district_elevs: dict[str, list[float]] = {}
    by_district_slopes: dict[str, list[float]] = {}

    for idx, cell in enumerate(all_cells):
        e_center = elev_values[idx * 3]
        e_north = elev_values[idx * 3 + 1]
        e_east = elev_values[idx * 3 + 2]
        cell.elevation_m = e_center
        if e_center is not None and e_north is not None and e_east is not None:
            dz_dy = (e_north - e_center) / run_m
            dz_dx = (e_east - e_center) / (run_m * max(0.3, math.cos(math.radians(cell.latitude))))
            slope_rad = math.atan(math.hypot(dz_dx, dz_dy))
            slope_deg = round(math.degrees(slope_rad), 1)
            cell.slope_deg = slope_deg
            by_district_elevs.setdefault(cell.district_id, []).append(e_center)
            by_district_slopes.setdefault(cell.district_id, []).append(slope_deg)
        elif e_center is not None:
            by_district_elevs.setdefault(cell.district_id, []).append(e_center)

        if cell.cell_type == "grid_cell":
            grid_features.append(
                {
                    "type": "Feature",
                    "id": cell.id,
                    "properties": {
                        "id": cell.id,
                        "district": cell.district_name,
                        "population": cell.population,
                        "elevationM": cell.elevation_m,
                        "slopeDeg": cell.slope_deg,
                        "riverDistanceKm": cell.river_distance_km,
                    },
                    "geometry": {"type": "Point", "coordinates": [cell.longitude, cell.latitude]},
                }
            )

    shelter_elevs = _batch_elevations([(s.latitude, s.longitude) for s in all_shelters])
    for sh, se in zip(all_shelters, shelter_elevs):
        sh.elevation_m = se

    for district in districts:
        elevs = by_district_elevs.get(district.id, [])
        slopes = by_district_slopes.get(district.id, [])
        if elevs:
            district.elevation_mean_m = round(sum(elevs) / len(elevs), 1)
            district.elevation_max_m = round(max(elevs), 1)
        if slopes:
            district.slope_mean_deg = round(sum(slopes) / len(slopes), 1)
            district.slope_max_deg = round(max(slopes), 1)

    db.commit()
    write_geojson(
        PROCESSED_DATA_DIR / "terrain_population_cells.geojson",
        grid_features,
        metadata={"source": "WorldPop 2020 1km UNadj + Copernicus DEM (Open-Meteo Elevation)", "generatedAt": now_iso},
    )
    upsert_data_source(
        db,
        source_id="worldpop-population",
        name="WorldPop India 1km Population Grid (2020 UNadj)",
        category="estimated",
        source_org="WorldPop (University of Southampton)",
        source_url="https://hub.worldpop.org/",
        licence="CC BY 4.0",
        status="active",
        record_count=len(districts),
        coverage_notes="Modeled 2020 UN-adjusted population aggregated inside exact DataMeet district boundaries; 100m tile instructions documented in DATA_SOURCES.md.",
        is_live=False,
        is_estimated=True,
        last_updated=now_iso,
    )
    upsert_data_source(
        db,
        source_id="copernicus-dem-terrain",
        name="Copernicus DEM Elevation & Slope (GLO-90/30 via Open-Meteo)",
        category="live",
        source_org="ESA / Copernicus Programme via Open-Meteo Elevation API",
        source_url="https://open-meteo.com/en/docs/elevation-api",
        licence="Copernicus DEM Licence / CC BY 4.0",
        status="active",
        record_count=len(all_cells) + len(all_shelters),
        coverage_notes="Real elevation & finite-difference slope (deg) sampled for all settlements, grid cells, and shelters.",
        is_live=True,
        is_estimated=False,
        last_updated=now_iso,
    )
    return summary


if __name__ == "__main__":
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as session:
        res = run_fetch_terrain_population(session)
        print("Terrain & Population complete:", json.dumps(res, indent=2))
