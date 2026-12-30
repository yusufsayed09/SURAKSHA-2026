import rasterio
import math
from pathlib import Path

pts = [
    (12.42, 75.73),
    (11.70, 76.10),
    (16.70, 74.20),
    (30.50, 79.00)
]

p = Path("data/raw/copernicus_dem")

print("\nLOCAL DEM ELEVATION TEST\n")

for lat, lon in pts:
    name = (
        f"Copernicus_DSM_COG_10_N{math.floor(lat):02d}"
        f"_00_E{math.floor(lon):03d}_00_DEM.tif"
    )

    file_path = p / name

    if not file_path.exists():
        print(f"{lat},{lon} | FILE MISSING: {name}")
        continue

    with rasterio.open(file_path) as ds:
        value = next(ds.sample([(lon, lat)], masked=True))[0]

        if getattr(value, "mask", False):
            print(f"{lat},{lon} | NoData")
        else:
            print(f"{lat},{lon} | Elevation: {float(value):.2f} m")

print("\nTEST COMPLETED")
