from __future__ import annotations

import numpy as np
import pandas as pd


def fit_rainfall_climatology(train_rain_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute long-term rainfall climatology strictly on TRAINING years ONLY:
      - clim_mean_annual_rain_mm
      - clim_mean_jjas_rain_mm
      - clim_p95_daily_rain_mm
      - clim_p90_3d_rain_mm
      - clim_p95_3d_rain_mm
    """
    work = train_rain_df.copy()
    work["date_dt"] = pd.to_datetime(work["date"])
    work["year"] = work["date_dt"].dt.year
    work["month"] = work["date_dt"].dt.month

    annual = work.groupby(["district_id", "year"])["precip_mm"].sum().groupby("district_id").mean().rename("clim_mean_annual_rain_mm")
    jjas = work[work["month"].isin([6, 7, 8, 9])].groupby(["district_id", "year"])["precip_mm"].sum().groupby("district_id").mean().rename("clim_mean_jjas_rain_mm")
    p95_daily = work.groupby("district_id")["precip_mm"].quantile(0.95).rename("clim_p95_daily_rain_mm")

    if "rain_3d" in work.columns:
        p90_3d = work.groupby("district_id")["rain_3d"].quantile(0.90).rename("clim_p90_3d_rain_mm")
        p95_3d = work.groupby("district_id")["rain_3d"].quantile(0.95).rename("clim_p95_3d_rain_mm")
        out = pd.concat([annual, jjas, p95_daily, p90_3d, p95_3d], axis=1).reset_index()
    else:
        out = pd.concat([annual, jjas, p95_daily], axis=1).reset_index()
        out["clim_p90_3d_rain_mm"] = out["clim_p95_daily_rain_mm"] * 2.2
        out["clim_p95_3d_rain_mm"] = out["clim_p95_daily_rain_mm"] * 2.5

    return out


def compute_rain_anomaly_percentile(
    df: pd.DataFrame,
    train_ref_df: pd.DataFrame,
) -> pd.Series:
    """
    Compute empirical percentile of `rain_3d` against the unit's TRAINING years distribution ONLY.
    Never peeks at validation or test rainfall quantiles.
    """
    ref_sorted: dict[str, np.ndarray] = {}
    for did, grp in train_ref_df.groupby("district_id"):
        vals = np.sort(grp["rain_3d"].dropna().to_numpy(dtype=np.float64))
        ref_sorted[str(did)] = vals

    pcts = np.full(len(df), 0.5, dtype=np.float32)
    for idx_pos, (did, val) in enumerate(zip(df["district_id"].astype(str), df["rain_3d"].fillna(0.0))):
        arr = ref_sorted.get(did)
        if arr is not None and len(arr) > 0:
            pcts[idx_pos] = float(np.searchsorted(arr, float(val), side="right") / len(arr))
    return pd.Series(pcts, index=df.index, name="rain_3d_percentile_train")
