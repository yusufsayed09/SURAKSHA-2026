# Model Card — Landslide Susceptibility (`landslide_susceptibility` v1.0.0)

## Intended Use
Static spatial susceptibility estimation (250 m resolution) across Kodagu, Wayanad, Kolhapur, Rudraprayag, and neighboring Western Ghats / Uttarakhand Himalayan terrain. Outputs decision-support probabilities and susceptibility tiers (**NOT** an official warning; always defer to IMD/NDMA/GSI/SDMA bulletins).

## Training & Evaluation Data
- **Positives**: NASA COOLR + local GSI CSVs + Chooralmala 2024 report (`348` cleaned events pooled across 23 districts).
- **Negatives**: Stratified random samples `>= 750 m` outside recorded landslides (`1:5` default ratio; `1:1` and `1:10` ablated).
- **Validation**: 10 km Spatial Block Cross-Validation (`4`-fold inner tuning, outer block test holdout) + Leave-One-District-Out on all 4 focus districts.

## Honest Performance Summary
- Selected Model: `SoftVote(Top3)`
- Honest Spatial Block CV PR-AUC: `0.6653`
- Held-out Spatial Test PR-AUC: `0.6150` (vs Rule Baseline `0.2073`), ROC-AUC: `0.8461`, Recall: `0.7286`, Precision: `0.3984`, Brier: `0.1002`
- Top 20% Highest-Risk Area captures `64.29%` of held-out landslides.

## Known Limitations
- Landslide catalogs under-report remote forested hillslopes relative to roadside settlements.
- NASA COOLR spatial precision varies (`~50%` coarser than `5 km`).
- Static WorldCover 2021 / DEM 90 m does not reflect real-time road cuts or forest clearing.
