# SURAKSHA – Intelligent Hazard Red-Zone, Carrying Capacity & Evacuation Decision-Support System

SURAKSHA is a frontend-only prototype for Indian disaster management authorities (NDMA / SDMA / DDMA) and citizens. It integrates multi-hazard red-zone identification, carrying capacity analysis, overcrowding-free shelter allocation, multimodal (land, water, air) evacuation routing, what-if scenario simulation, and an offline-capable PWA citizen portal in **English, Hindi, and Kannada**.

## Tech Stack

- **Framework**: React 18 + Vite + TypeScript
- **Styling & UI**: Tailwind CSS + Radix/shadcn primitives + `lucide-react`
- **Mapping**: `react-leaflet` + Leaflet + OpenStreetMap tiles (no API key) + `leaflet.heat` + `react-leaflet-cluster`
- **Charts**: Recharts
- **State & Fetching**: Zustand + TanStack Query (`30s` live KPI/alert auto-refresh)
- **Routing & i18n**: React Router v6 + `react-i18next` (`en`, `hi`, `kn`)
- **PWA**: `vite-plugin-pwa` (caches app shell, OSM map tiles, and last fetched shelters/alerts for offline citizen access)

## Quick Start

```bash
npm install
cp .env.example .env
npm run dev
```

Build & lint:

```bash
npm run build
npm run lint
```

## Switching Between Mock Mode and Real Backend

All data fetching goes through `src/services/*` controlled by **one config flag** in `src/config/env.ts` (`.env`):

```env
# Mock prototype mode (default)
VITE_USE_MOCK=true
VITE_API_BASE_URL=http://localhost:8000
```

To connect a real REST + WebSocket backend later:

1. Set `VITE_USE_MOCK=false` and `VITE_API_BASE_URL=https://your-api-host` in `.env`.
2. Implement the endpoints documented in [`docs/API_CONTRACT.md`](./docs/API_CONTRACT.md).
3. No UI component or hook changes are required—components never import `/src/mocks` directly.

## Folder Structure

```text
src/
  algorithms/      # Pure TS algorithms (Haversine, priority scoring, greedy allocation, evacuation time)
  components/
    common/        # RiskBadge, HazardIcon, StatCard, CapacityBar, States, LanguageSwitcher, ThemeToggle
    dashboard/     # KpiHeader, ZoneDetailDrawer
    layout/        # AuthorityLayout (dark navy sidebar), CitizenLayout (mobile bottom tab bar)
    map/           # BaseMap, HazardZoneLayer, DensityHeatLayer, ShelterMarkers, ResourceMarkers, RouteLayer
    ui/            # Reusable accessible shadcn/ui primitives
  config/          # env.ts, hazards.ts, riskLevels.ts (single source of truth for icons & colors)
  hooks/           # TanStack Query hooks (useZones, useShelters, useAlerts, useEvacuationPlan, useOperations)
  locales/         # en.json, hi.json, kn.json
  mocks/           # Realistic Indian static datasets across Kerala, Assam, Odisha, Uttarakhand, Karnataka
  pages/
    LandingPage.tsx
    citizen/       # My Area Risk, Live Alerts (+ Web Audio siren), Safe Shelters, SOS/Safe, Emergency Kit
    authority/     # Command Map, Priority List, Carrying Capacity, Allocation, Evacuation, Simulator, Alerts, Resources, Rehab, Reports
  services/        # Clean REST/WebSocket + mockClient abstraction
  store/           # Zustand global UI & persisted state
  types/           # Complete TypeScript contracts
```

## Demo Walkthrough & Live Presentation Tips

### 1. Run Backend & Frontend Locally (Windows PowerShell)

Terminal 1 — FastAPI Backend (`http://localhost:8000`):

```powershell
cd "D:\SURAKSHA 2\backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Frontend (`http://localhost:5173`):

```powershell
cd "D:\SURAKSHA 2"
npm run dev
```

*(Note: Ensure `.env` has `VITE_USE_MOCK=false` for live API data, or `VITE_USE_MOCK=true` for offline-only demo mode.)*

### 2. Built-in Demo Safety Net (`Ctrl+Shift+D`)

During live demos or development (`import.meta.env.DEV` or `VITE_DEMO_MODE=true`), press **`Ctrl+Shift+D`** (or `Cmd+Shift+D` on macOS) anywhere in the app to open **Demo & Resilience Controls**:

- **Use offline demo dataset**: Switch cleanly onto local mock datasets without editing `.env` (also offered automatically via a **"Use demo data"** button in the connection banner whenever the backend is unreachable).
- **Simulate backend offline**: Preview offline recovery banner + cached stale-data chip without stopping `uvicorn`.
- **Simulate ML offline**: Preview non-blocking `"ML: offline"` status in Alerts and Reports if `/api/ml/*` packages are unavailable.
- **Simulate slow network (+2s)**: Add 2s latency to API/mock fetches to inspect domain skeleton loaders and spinners.
- **Force empty data**: Preview calm empty states and quick reset actions across tables and feeds.

### 3. Dual-Viewport Walkthrough

- Open `/authority` on a laptop for the Command Map (with 25 zones, district/village drill-down, carrying capacity gauges, shelter allocation, and multimodal evacuation routing).
- Open `/citizen` in a narrow mobile viewport (`360px`–`390px`) side-by-side to test GPS detection, multilingual alerts (`EN`/`हिं`/`ಕ`), siren + vibration, nearest hazard-safe shelters, and offline SMS SOS fallback.
