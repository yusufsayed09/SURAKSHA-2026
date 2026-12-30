"""
Enrich existing PopulationCell rows with terrain attributes.
This script updates only elevation_m, slope_deg and river_distance_km.
It does not delete or recreate population records.
Run from the backend directory:
    .\.venv\Scripts\python.exe -m pipeline.enrich_population_terrain
"""
import math
import numpy as np

from app.db import SessionLocal
from app.models import PopulationCell
from pipeline.fetch_terrain_population import (
    _batch_elevations,
    _load_river_sample_points,
)

def nearest_river_distances_km(
    cells: list[PopulationCell],
    river_points: list[tuple[float, float]],
) -> list[float | None]:
    """Vectorized haversine distance, processed in small chunks to limit memory."""
    if not river_points:
        return [None] * len(cells)

    cell_coords = np.radians(
        np.array([(c.latitude, c.longitude) for c in cells], dtype=float)
    )
    river_coords = np.radians(np.array(river_points, dtype=float))

    river_lat = river_coords[:, 0][None, :]
    river_lon = river_coords[:, 1][None, :]
    result: list[float] = []

    for start in range(0, len(cells), 128):
        chunk = cell_coords[start:start + 128]
        lat1 = chunk[:, 0][:, None]
        lon1 = chunk[:, 1][:, None]
        dlat = river_lat - lat1
        dlon = river_lon - lon1
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat1) * np.cos(river_lat) * np.sin(dlon / 2.0) ** 2
        )
        a = np.clip(a, 0.0, 1.0)
        distances = 6371.0 * 2.0 * np.arcsin(np.sqrt(a))
        result.extend(np.round(np.min(distances, axis=1), 2).tolist())

    return result


def main() -> None:
    db = SessionLocal()
    try:
        cells = db.query(PopulationCell).order_by(PopulationCell.id).all()
        if not cells:
            print("No PopulationCell records found; nothing to enrich.")
            return

        print(f"Population records loaded: {len(cells)}")
        print("Loading river sample points...")
        river_points = _load_river_sample_points()
        print(f"River sample points: {len(river_points)}")

        print("Calculating nearest-river distances...")
        river_distances = nearest_river_distances_km(cells, river_points)

        # Use the same 220 m north/east finite-difference method as the existing ETL.
        offset_deg = 0.002
        query_points: list[tuple[float, float]] = []
        for cell in cells:
            query_points.extend([
                (float(cell.latitude), float(cell.longitude)),
                (float(cell.latitude) + offset_deg, float(cell.longitude)),
                (float(cell.latitude), float(cell.longitude) + offset_deg),
            ])

        print(
            f"Requesting/caching elevation samples for {len(query_points)} "
            "coordinates. This may take several minutes."
        )
        elevations = _batch_elevations(query_points)

        updated_elevation = 0
        updated_slope = 0
        updated_river = 0
        run_m = 222.0

        for idx, cell in enumerate(cells):
            e_center = elevations[idx * 3]
            e_north = elevations[idx * 3 + 1]
            e_east = elevations[idx * 3 + 2]

            if e_center is not None:
                cell.elevation_m = float(e_center)
                updated_elevation += 1

            if e_center is not None and e_north is not None and e_east is not None:
                dz_dy = (e_north - e_center) / run_m
                dz_dx = (e_east - e_center) / (
                    run_m * max(0.3, math.cos(math.radians(float(cell.latitude))))
                )
                slope_rad = math.atan(math.hypot(dz_dx, dz_dy))
                cell.slope_deg = round(math.degrees(slope_rad), 1)
                updated_slope += 1

            river_distance = river_distances[idx]
            if river_distance is not None:
                cell.river_distance_km = float(river_distance)
                updated_river += 1

        db.commit()

        print("\nTerrain enrichment committed successfully.")
        print(f"Elevation updated: {updated_elevation}/{len(cells)}")
        print(f"Slope updated: {updated_slope}/{len(cells)}")
        print(f"River distance updated: {updated_river}/{len(cells)}")
        print(f"Population records preserved: {len(cells)}")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
