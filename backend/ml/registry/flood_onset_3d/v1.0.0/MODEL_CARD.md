# Model Card — Task C Variant: 1–3 Day Flood Onset Forecast (`flood_onset_3d` v1.0.0)

## Intended Use
District-day dynamic hazard probability nowcast/early-warning support across Kodagu, Wayanad, Kolhapur, Rudraprayag, and neighboring basins. **Decision support only — always defer to IMD / NDMA / CWC / SDMA warnings.**

## Training & Evaluation Data
- **Train+CV**: `2007` through `< 2019-01-01` (`66768` monsoon days) via expanding-window CV with `30`-day purge gap & event-level grouping.
- **Final Held-out Test**: `>= 2019-01-01` (`27820` monsoon days, `596` positive days).
- **Predictors**: Strict causal antecedent rainfall (`<= t-1`), upstream catchment totals, Caine ID exceedance ratio, training-only rainfall quantiles, and static terrain / hydrological summaries.

## Honest Performance Summary
- Selected Model: `SoftVote(Top3)`
- Honest Expanding-Window CV PR-AUC: `0.0630`
- Held-out Test PR-AUC: `0.0658` (vs Rule Baseline `0.0410`), ROC-AUC: `0.7102`, Recall: `0.3104`, Precision: `0.0749`, Brier: `0.0207`

## Known Limitations
- District-level IFI flood events & NASA COOLR point catalogs omit smaller unrecorded incidents (`2007–2024`).
- Open-Meteo / NASA POWER grid centroids smooth sub-10 km convective cloudbursts.
