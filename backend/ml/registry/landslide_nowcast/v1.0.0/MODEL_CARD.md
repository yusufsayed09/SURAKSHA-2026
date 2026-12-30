# Model Card — Task B: Dynamic Landslide Nowcast (District-Day) (`landslide_nowcast` v1.0.0)

## Intended Use
District-day dynamic hazard probability nowcast/early-warning support across Kodagu, Wayanad, Kolhapur, Rudraprayag, and neighboring basins. **Decision support only — always defer to IMD / NDMA / CWC / SDMA warnings.**

## Training & Evaluation Data
- **Train+CV**: `2007` through `< 2018-01-01` (`61204` monsoon days) via expanding-window CV with `30`-day purge gap & event-level grouping.
- **Final Held-out Test**: `>= 2018-01-01` (`38948` monsoon days, `70` positive days).
- **Predictors**: Strict causal antecedent rainfall (`<= t-1`), upstream catchment totals, Caine ID exceedance ratio, training-only rainfall quantiles, and static terrain / hydrological summaries.

## Honest Performance Summary
- Selected Model: `extra_trees`
- Honest Expanding-Window CV PR-AUC: `0.0507`
- Held-out Test PR-AUC: `0.0034` (vs Rule Baseline `0.0051`), ROC-AUC: `0.6919`, Recall: `0.0714`, Precision: `0.0020`, Brier: `0.0019`

## Known Limitations
- District-level IFI flood events & NASA COOLR point catalogs omit smaller unrecorded incidents (`2007–2024`).
- Open-Meteo / NASA POWER grid centroids smooth sub-10 km convective cloudbursts.
