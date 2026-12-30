# SURAKSHA ML Pipeline — Public Data Sources, Licenses & Provenance

All training and evaluation inputs come exclusively from verified public datasets cached with SHA-256 checksums in `backend/ml/data/raw/_download_manifest.json`. Zero fake events, labels, or synthetic meteorological records are generated.

## 1. Automated Ingested Datasets

| Dataset | Organization | Source URL | Licence | Coverage & Notes | Cached Artifacts |
|---|---|---|---|---|---|
| **Census 2011 District Boundaries** | DataMeet Community Maps | https://github.com/datameet/maps/tree/master/Districts/Census_2011 | CC BY 2.5 IN / ODbL | 26 districts: 4 focus (`Kodagu`, `Wayanad`, `Kolhapur`, `Rudraprayag`) + 22 Western Ghats / Himalayan neighbors (`districts.parquet`). | `ml/data/raw/datameet/2011_Dist.*` |
| **India Flood Inventory v3 & DFSI** | HydroSense Lab, IIT Delhi | https://github.com/hydrosenselab/India-Flood-Inventory / https://zenodo.org/records/16994648 | CC BY-NC 4.0 | District-level flood start/end dates (`1967–2023`) parsed with Mac CR (`\r`) CSV decoder & multi-district explosion (`India_Flood_Inventory_v3.csv`, `District_FloodImpact.csv`, `District_FloodedArea.csv`, `DFSI.csv`). | `ml/data/raw/floods/` |
| **NASA COOLR Landslide Catalog** | NASA Goddard Space Flight Center | https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/COOLR_Reports_Points/FeatureServer/0 | Public Domain (NASA) | Point landslide occurrences (`event_date`, coordinates, `location_accuracy`, triggers) across Western Ghats + Uttarakhand, plus documented 2024 Mundakkai–Chooralmala report. Legacy GLC static CSV URL (`data.nasa.gov/docs/legacy/...`) returned HTTP 403, so live Earthdata FeatureServer was used cleanly. | `ml/data/raw/landslides/` |
| **Open-Meteo ERA5 Archive & NASA POWER** | Open-Meteo / NASA Langley | https://archive-api.open-meteo.com/v1/archive & https://power.larc.nasa.gov/ | CC BY 4.0 / Public Domain | Daily rainfall (`precip_mm`, `et0_mm`, `temp_max_c`) for all 26 districts from `2007-01-01` to `2024-11-30` (`170,144` district-days). NASA POWER `PRECTOTCORR` cross-checks and fills districts when Open-Meteo enforces per-minute HTTP 429 throttles. | `ml/data/raw/rainfall/` |
| **Copernicus DEM GLO-90 (90 m)** | ESA / Airbus | https://copernicus-dem-90m.s3.amazonaws.com/ | Copernicus DEM Licence | Full 1°×1° 90 m elevation tiles covering all focus & landslide districts (`1200×1200` pixels/tile) used to compute slope, aspect, plan/profile curvature, TPI, TRI, roughness, relative relief, D8 flow accumulation, TWI & HAND. (Note: GLO-90 chosen over GLO-30 due to 8.5× faster non-throttled S3 throughput.) | `ml/data/raw/dem90/` |
| **OpenStreetMap Hydrology & Roads** | OpenStreetMap Contributors | https://overpass-api.de/api/interpreter | ODbL | River/stream networks, major roads (`trunk`/`primary`/`secondary`), and settlements clipped across Western Ghats and Uttarakhand. | `ml/data/raw/osm/` |
| **ESA WorldCover 10 m (2021 v200)** | ESA WorldCover Consortium | https://esa-worldcover.s3.eu-central-1.amazonaws.com/ | CC BY 4.0 | 10 m land cover classification (tree cover, shrubland, grassland, cropland, built-up, bare, water) read cleanly via COG overview (`~80 m`) for focus & landslide regions. | `ml/data/raw/worldcover/` |
| **ISRIC SoilGrids v2.0 (0–30 cm)** | ISRIC World Soil Information | https://rest.isric.org/soilgrids/v2.0/properties/query | CC BY 4.0 | Depth-weighted `0–30 cm` mean clay, sand, silt, and bulk density sampled at interior points across all 26 districts. | `ml/data/raw/soil/` |

## 2. Datasets Requiring Manual Portal Download / Authentication

In accordance with SURAKSHA's strict anti-bypass & zero-fabrication rules, datasets behind portal accounts, interactive CAPTCHAs, or manual distribution are documented here without automated bypass or synthetic replacement:

1. **IMD Gridded Daily Rainfall `0.25°` Binary Grids (`1901–present`)**
   - *Why optional/manual*: `imdpune.gov.in` HTTP `.grd` downloads frequently stall or time out from automated clients.
   - *How to add*: Run interactively on an Indian network or download annual `.grd` files via `imdlib.get_data('rain', 2007, 2024, fn_format='yearwise', file_dir='backend/ml/data/raw/imd')`. `ml/ingest/rainfall.py` automatically detects `.grd` files in `backend/ml/data/raw/imd/`, replaces `-999` with `NaN`, clips `<0` or `>1500 mm/day`, and merges `imd_rain_mm`.
2. **GSI Bhukosh National Landslide Inventory & 1:2M Lithology/Faults** (`https://bhukosh.gsi.gov.in/`)
   - *Why manual*: Requires interactive Bhukosh portal login & CAPTCHA.
   - *How to add*: Log into Bhukosh -> Spatial Search -> export Natural Hazards Landslide Points (CSV) into `backend/ml/data/raw/landslides/` and Lithology/Lineament GeoJSON/Shapefiles into `backend/ml/data/raw/geology/`, then re-run `make data`.
3. **NRSC / ISRO Landslide Atlas of India (2023)** (`https://bhuvan-app1.nrsc.gov.in/`)
   - *Why manual*: Published primarily as district summary report & interactive Bhuvan WMS viewer (district ranks `#1` Rudraprayag, `#13` Wayanad, `#21` Kodagu are already encoded as metadata context).
4. **Microsoft Planetary Computer Sentinel-2 NDVI** (`https://planetarycomputer.microsoft.com/`)
   - *Status*: Skipped for baseline models to avoid heavy multi-band STAC raster downloads; static ESA WorldCover tree-cover/built-up/bare fractions serve as primary vegetation/landuse predictors.

## 3. Known Gaps & Biases
- **Reporting Bias in Landslides (NASA COOLR / GSI)**: Roadside and populated valley landslides are heavily over-represented relative to remote dense forest slopes; COOLR reports cluster primarily in `2007–2019`.
- **Spatial Precision**: Approximately half of COOLR points have `location_accuracy > 5 km` (`10 km` or `25 km`); Task A spatial susceptibility filters or down-weights coarse points (`> 5 km`).
- **District-Level Flood Labels (IFI v3)**: Most historical IFI rows give district name + start/end dates rather than exact flooded village coordinates, making flood modeling best suited to the **district-day** scale (Task C) rather than sub-km cell classification.

## 4. Cached Checksum Manifest Summary
- Total cached source files tracked in `_download_manifest.json`: **119**
- Ingestion run summary: `{"districts": 26, "floods": 1264, "landslides": 358, "rainfall_rows": 170144, "dem": {"tiles": ["N09E076", "N09E077", "N10E075", "N10E076", "N10E077", "N11E075", "N11E076", "N11E077", "N12E074", "N12E075", "N12E076", "N13E074", "N13E075", "N13E076", "N14E074", "N14E075", "N15E073", "N15E074", "N15E075", "N16E073", "N16E074", "N17E073", "N17E074", "N18E073", "N28E078", "N28E079", "N29E078", "N29E079", "N29E080", "N29E081", "N30E077", "N30E078", "N30E079", "N30E080", "N30E081", "N31E077", "N31E078", "N31E079", "N31E080"], "tile_count": 39, "resolution_m": 90}, "osm": {"rivers": 5077, "roads": 32266}, "landcover": {"tiles": ["N09E075", "N12E072", "N12E075", "N15E072", "N27E078", "N30E078"], "count": 6, "tile_span_deg": 3}, "soil": {"wcs_tiles": ["soilgrids_western_ghats_clay_5_15cm.tif", "soilgrids_western_ghats_sand_5_15cm.tif", "soilgrids_western_ghats_silt_5_15cm.tif", "soilgrids_western_ghats_bdod_5_15cm.tif", "soilgrids_himalayas_clay_5_15cm.tif", "soilgrids_himalayas_sand_5_15cm.tif", "soilgrids_himalayas_silt_5_15cm.tif", "soilgrids_himalayas_bdod_5_15cm.tif"], "tile_count": 8}}`
