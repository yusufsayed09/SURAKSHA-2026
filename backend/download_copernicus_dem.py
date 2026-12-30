import httpx
from pathlib import Path
import time

names = [
    "N11_00_E075", "N11_00_E076",
    "N12_00_E075", "N12_00_E076",
    "N15_00_E073", "N15_00_E074",
    "N16_00_E073", "N16_00_E074",
    "N17_00_E073", "N17_00_E074",
    "N30_00_E078", "N30_00_E079",
]

folder = Path("data/raw/copernicus_dem")
folder.mkdir(parents=True, exist_ok=True)

with httpx.Client(timeout=180, follow_redirects=True) as client:
    for i, name in enumerate(names, 1):
        tile = f"Copernicus_DSM_COG_10_{name}_00_DEM"
        url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"
        destination = folder / f"{tile}.tif"

        if destination.exists() and destination.stat().st_size > 0:
            print(f"[{i}/12] Already exists: {destination.name}")
            continue

        for attempt in range(1, 5):
            try:
                print(f"[{i}/12] Downloading {destination.name} (attempt {attempt})")
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    temp = destination.with_suffix(".tif.part")
                    with temp.open("wb") as file:
                        for chunk in response.iter_bytes(1024 * 1024):
                            file.write(chunk)

                temp.replace(destination)
                print(f"Completed: {destination.stat().st_size / 1048576:.2f} MB")
                break

            except Exception as exc:
                print(f"Failed: {exc}")
                if temp.exists():
                    temp.unlink()
                if attempt == 4:
                    raise
                time.sleep(attempt * 5)

print("All 12 DEM downloads completed.")
