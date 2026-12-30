# SURAKSHA Backend (Real-Data FastAPI Service)

Python FastAPI + SQLite + SQLAlchemy backend powered by real public disaster datasets for the 4 primary focus districts:
- **Kodagu (Karnataka)** — Landslides, monsoon rain, flash floods
- **Kolhapur (Maharashtra)** — Panchganga / Krishna river floods, inundation
- **Wayanad (Kerala)** — Landslides, heavy rain, floods (NRSC Landslide Atlas Rank #13)
- **Rudraprayag (Uttarakhand)** — Landslides, flash floods, cloudbursts (NRSC Landslide Atlas Rank #1)

## 1. Setup

```bash
cd backend
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

> **Windows Application Control Note**: If Windows Smart App Control blocks `pandas`, `geopandas`, or `rasterio` C-extension `.pyd` files, the pipeline automatically falls back to pure-Python `pyshp`, `tifffile`, `csv`, `numpy`, and `shapely`.

## 2. Run the Real-Data ETL Pipeline

```bash
python -m pipeline.run_all
```

Pass `--refresh` to force re-downloading cached raw files under `backend/data/raw/`.
Processed GeoJSON layers are exported to `backend/data/processed/`, and normalized tables are stored in `backend/suraksha.db`.

You can also run individual extractors:
- `python -m pipeline.fetch_boundaries`
- `python -m pipeline.fetch_floods`
- `python -m pipeline.fetch_landslides`
- `python -m pipeline.fetch_osm`
- `python -m pipeline.fetch_weather`
- `python -m pipeline.fetch_terrain_population`

## 3. Start the API Server

```bash
uvicorn app.main:app --reload --port 8000
```

- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`
- Background scheduler refreshes Open-Meteo weather every `WEATHER_REFRESH_MINUTES` (default `30` min) and recomputes risk scores.

## 4. Connect the Frontend

In the project root `.env`:

```env
VITE_USE_MOCK=false
VITE_API_BASE_URL=http://localhost:8000/api
```

Then run `npm run dev` in the root folder (`http://localhost:5173`).

## 5. ML Models (Honest Risk Pipeline)

Reproducible end-to-end training, calibration, SHAP explainability, and serving for landslide susceptibility, landslide nowcast, and flood nowcast/onset:

```bash
cd backend
make data       # Download & checksum-cache raw Copernicus DEM 90m, OSM, WorldCover, SoilGrids, NASA POWER/Open-Meteo, NASA COOLR & IITD IFI
make features   # Clean events, write reports/data_quality.md, engineer leakage-free causal & spatial datasets
make train      # Run 50-trial Optuna tuning per model family, calibration, ensembling & registry v1.0.0 export
make evaluate   # Inspect honest CV vs held-out test metrics across all 4 tasks
make export     # List exported GeoTIFF & GeoJSON susceptibility layers
make test       # Run leakage, schema validation, golden input, and FastAPI endpoint tests
```

Retrain when new events arrive (bumps registry semver and updates `LATEST` only if held-out PR-AUC improves by >= 0.005):

```bash
python -m ml.models.retrain --trials 50
```

Inference modes via `RISK_ENGINE` in `backend/.env`:
- `rules`: legacy heuristic risk scoring only
- `ml`: pure ML probability-calibrated risk engine (`GET /api/ml/landslide/nowcast`, `GET /api/ml/flood/nowcast`, `POST /api/ml/predict`)
- `blend` (default): combines calibrated ML probability (`0.7` weight) with legacy hydrological heuristic (`0.3` weight), with automatic rule fallback on missing/OOD inputs.
