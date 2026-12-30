# SURAKSHA ML Data Quality & Class-Balance Report

Generated automatically prior to any model training (`ml/datasets/clean_events.py`).

## 1. Cleaning & Deduplication Summary
- **Districts loaded**: 26 (4 focus + 22 pooled neighbor districts)
- **Landslide events**: 358 raw → **348 cleaned** (10 spatial-temporal duplicates merged within 1 km & ±2 days)
  - Focus districts only: **41** total (`24` with `location_accuracy <= 5 km`)
  - Pooled (Focus + Neighbors): **348** total (`175` with `location_accuracy <= 5 km`)
- **Flood events**: 1264 raw → **1252 cleaned** (12 duplicate district-date intervals merged)
  - Focus districts only: **281** district-events (1967–2023)
  - Pooled (Focus + Neighbors): **1252** district-events
- **Daily weather panel**: 170144 district-days (`2007-01-01` to `2024-11-30`)
  - Missing raw precipitation rows: 0 (0.00%), long gaps (>=3d): 0
- **SoilGrids samples**: 26 sub-district points across 26 districts

## 2. Small-Sample & Neighbor-Pooling Decision
- **Warning (< 30 positives in single focus districts)**: Individual focus districts have limited precise landslide points (`< 30` in Kodagu/Kolhapur/Rudraprayag/Wayanad individually). For instance, all 4 focus districts combined contain only `41` landslide points (`24` at ≤5 km).
- **Honest Solution (Zero Faking)**: We pool ecologically and hydrologically neighboring Western Ghats and Uttarakhand Himalayan districts (`22` neighbors, totaling `348` landslides and `1252` floods) strictly inside the training set, while reporting **strict Spatial Block CV, Leave-One-District-Out, and focus-district test breakdowns** separately.

## 3. Class Counts by Focus District & Pooled Region

| District | Is Focus | Clean Landslides (Total / ≤5 km) | Clean Floods (All Years / ≥2007) |
|---|---|---|---|
| Kodagu (Karnataka) | YES | 7 / 4 | 60 / 36 |
| Kolhapur (Maharashtra) | YES | 6 / 6 | 54 / 24 |
| Rudraprayag (Uttarakhand) | YES | 16 / 7 | 18 / 13 |
| Wayanad (Kerala) | YES | 12 / 7 | 149 / 109 |
| Bageshwar (Uttarakhand) | Neighbor | 2 / 1 | 10 / 4 |
| Chamoli (Uttarakhand) | Neighbor | 43 / 21 | 29 / 17 |
| Chikmagalur (Karnataka) | Neighbor | 0 / 0 | 21 / 8 |
| Dakshina Kannada (Karnataka) | Neighbor | 26 / 14 | 74 / 38 |
| Garhwal (Uttarakhand) | Neighbor | 19 / 8 | 17 / 9 |
| Hassan (Karnataka) | Neighbor | 6 / 1 | 45 / 29 |
| Idukki (Kerala) | Neighbor | 36 / 21 | 115 / 58 |
| Kannur (Kerala) | Neighbor | 9 / 5 | 90 / 44 |
| Kozhikode (Kerala) | Neighbor | 11 / 7 | 113 / 46 |
| Malappuram (Kerala) | Neighbor | 7 / 4 | 97 / 50 |
| Nainital (Uttarakhand) | Neighbor | 10 / 6 | 13 / 3 |
| Pithoragarh (Uttarakhand) | Neighbor | 21 / 6 | 18 / 10 |
| Ratnagiri (Maharashtra) | Neighbor | 9 / 4 | 64 / 31 |
| Sangli (Maharashtra) | Neighbor | 0 / 0 | 32 / 16 |
| Satara (Maharashtra) | Neighbor | 0 / 0 | 49 / 27 |
| Shimoga (Karnataka) | Neighbor | 3 / 2 | 44 / 26 |
| Sindhudurg (Maharashtra) | Neighbor | 6 / 3 | 53 / 29 |
| Tehri Garhwal (Uttarakhand) | Neighbor | 18 / 9 | 21 / 10 |
| The Nilgiris (Tamil Nadu) | Neighbor | 16 / 10 | 27 / 10 |
| Udupi (Karnataka) | Neighbor | 2 / 1 | 39 / 27 |
| Uttara Kannada (Karnataka) | Neighbor | 7 / 3 | 0 / 0 |
| Uttarkashi (Uttarakhand) | Neighbor | 56 / 25 | 0 / 0 |

## 4. Positive Event Distribution by Year (2007–2024)

| Year | Landslides (All / Focus) | Flood Events (All / Focus) |
|---|---|---|
| 2007 | 12 / 1 | 44 / 15 |
| 2008 | 6 / 0 | 24 / 7 |
| 2009 | 10 / 0 | 33 / 5 |
| 2010 | 53 / 3 | 33 / 7 |
| 2011 | 38 / 3 | 38 / 11 |
| 2012 | 11 / 0 | 12 / 6 |
| 2013 | 57 / 5 | 26 / 13 |
| 2014 | 6 / 2 | 27 / 9 |
| 2015 | 28 / 2 | 46 / 7 |
| 2016 | 21 / 0 | 34 / 9 |
| 2017 | 24 / 0 | 29 / 9 |
| 2018 | 67 / 17 | 29 / 7 |
| 2019 | 7 / 4 | 76 / 25 |
| 2020 | 2 / 0 | 68 / 16 |
| 2021 | 3 / 3 | 70 / 16 |
| 2022 | 1 / 0 | 46 / 8 |
| 2023 | 0 / 0 | 39 / 12 |
| 2024 | 1 / 1 | 0 / 0 |

## 5. Missingness & Outlier Checks
- Weather `precip_mm` min/max: `0.0` / `298.9 mm/day` (clipped at `[0, 1500]` mm/day)
- Weather `precip_mm` > 300 mm/day extreme tail count: `0` days
- Landslide `location_accuracy_km` missing or > 5 km: `173` / `348`
- Soil `soil_clay_g_kg` missing: `0.0%`
- Soil `soil_sand_g_kg` missing: `0.0%`
- Soil `soil_silt_g_kg` missing: `0.0%`
- Soil `soil_bulk_density_cg_cm3` missing: `0.0%`
