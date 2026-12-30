from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Upstream drainage donor mapping for dynamic riverine basin antecedent rainfall (Task C)
# Maps downstream district_id -> list of upstream catchment district_ids
UPSTREAM_BASIN_MAP: dict[str, list[str]] = {
    "mh-kolhapur": ["mh-satara", "mh-kolhapur"],
    "mh-sangli": ["mh-satara", "mh-kolhapur", "mh-sangli"],
    "uk-rudraprayag": ["uk-chamoli", "uk-uttarkashi", "uk-rudraprayag"],
    "uk-tehri_garhwal": ["uk-uttarkashi", "uk-rudraprayag", "uk-tehri_garhwal"],
    "uk-garhwal": ["uk-chamoli", "uk-rudraprayag", "uk-tehri_garhwal", "uk-garhwal"],
    "ka-kodagu": ["ka-kodagu", "ka-hassan"],
    "kl-wayanad": ["kl-wayanad", "ka-kodagu", "tn-the_nilgiris"],
    "ka-dakshina_kannada": ["ka-kodagu", "ka-hassan", "ka-chikmagalur", "ka-dakshina_kannada"],
    "kl-kozhikode": ["kl-wayanad", "kl-kozhikode"],
}

DYNAMIC_RAINFALL_FEATURE_COLS = [
    "rain_d1",
    "rain_3d",
    "rain_7d",
    "rain_15d",
    "rain_30d",
    "log1p_rain_3d",
    "log1p_rain_30d",
    "rain_ratio_3d_30d",
    "max_1d_in_7d",
    "max_3d_in_15d",
    "consecutive_wet_days",
    "et0_7d_sum",
    "moisture_surplus_15d",
    "upstream_rain_3d",
    "upstream_rain_7d",
    "id_threshold_ratio",
    "doy_sin",
    "doy_cos",
    "day_of_monsoon",
]


def _consecutive_wet_shifted(precip: pd.Series, wet_thresh_mm: float = 2.5) -> pd.Series:
    """Count consecutive wet days strictly BEFORE day t (ends at t-1, never touches t)."""
    shifted = precip.shift(1).fillna(0.0).to_numpy(dtype=np.float64)
    out = np.zeros(len(shifted), dtype=np.float32)
    streak = 0
    for i, val in enumerate(shifted):
        if val >= wet_thresh_mm:
            streak += 1
        else:
            streak = 0
        out[i] = streak
    return pd.Series(out, index=precip.index)


def compute_strict_causal_rainfall_features(rain_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ALL dynamic rainfall features with strict causal shift (shift(1) / closed='left' equivalent):
    Features assigned to row `date == t` depend EXCLUSIVELY on weather up to `t - 1`.
    Future leakage is structurally impossible and verified by `ml/tests/test_features_leakage.py`.
    """
    df = rain_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["district_id", "date_dt"]).reset_index(drop=True)

    # Shifted daily rainfall strictly ending at t-1
    p_lag1 = df.groupby("district_id")["precip_mm"].shift(1).fillna(0.0)
    et0_lag1 = df.groupby("district_id")["et0_mm"].shift(1).fillna(4.0) if "et0_mm" in df.columns else pd.Series(4.0, index=df.index)

    g_p = p_lag1.groupby(df["district_id"])
    g_e = et0_lag1.groupby(df["district_id"])

    df["rain_d1"] = p_lag1.astype(np.float32)
    df["rain_3d"] = g_p.transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(np.float32)
    df["rain_7d"] = g_p.transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.float32)
    df["rain_15d"] = g_p.transform(lambda s: s.rolling(15, min_periods=1).sum()).astype(np.float32)
    df["rain_30d"] = g_p.transform(lambda s: s.rolling(30, min_periods=1).sum()).astype(np.float32)

    df["log1p_rain_3d"] = np.log1p(df["rain_3d"]).astype(np.float32)
    df["log1p_rain_30d"] = np.log1p(df["rain_30d"]).astype(np.float32)
    df["rain_ratio_3d_30d"] = (df["rain_3d"] / (df["rain_30d"] + 1.0)).astype(np.float32)

    df["max_1d_in_7d"] = g_p.transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)
    r3_series = df["rain_3d"]
    df["max_3d_in_15d"] = r3_series.groupby(df["district_id"]).transform(lambda s: s.rolling(15, min_periods=1).max()).astype(np.float32)
    df["consecutive_wet_days"] = df.groupby("district_id")["precip_mm"].transform(_consecutive_wet_shifted).astype(np.float32)

    df["et0_7d_sum"] = g_e.transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.float32)
    et0_15 = g_e.transform(lambda s: s.rolling(15, min_periods=1).sum()).astype(np.float32)
    df["moisture_surplus_15d"] = (df["rain_15d"] - et0_15).astype(np.float32)

    # Classic Caine (1980) empirical Intensity-Duration threshold:
    # Mean rainfall intensity I (mm/h) over 72h (= rain_3d / 72.0) vs Caine limit 14.82 * 72^(-0.39) ~= 2.79 mm/h (or ~200mm/72h)
    caine_72h_threshold = 14.82 * (72.0 ** (1.0 - 0.39))  # ~= 201.0 mm over 72 hours
    df["id_threshold_ratio"] = (df["rain_3d"] / caine_72h_threshold).astype(np.float32)

    # Upstream basin rainfall (from causal shifted rain_3d / rain_7d of upstream catchment districts)
    pivot_3d = df.pivot(index="date_dt", columns="district_id", values="rain_3d")
    pivot_7d = df.pivot(index="date_dt", columns="district_id", values="rain_7d")
    up_3d_map: dict[str, pd.Series] = {}
    up_7d_map: dict[str, pd.Series] = {}
    for did in df["district_id"].unique():
        donors = [d for d in UPSTREAM_BASIN_MAP.get(did, [did]) if d in pivot_3d.columns]
        if not donors:
            donors = [did]
        up_3d_map[did] = pivot_3d[donors].mean(axis=1)
        up_7d_map[did] = pivot_7d[donors].mean(axis=1)

    up_3d_df = pd.DataFrame(up_3d_map).stack().rename("upstream_rain_3d")
    up_7d_df = pd.DataFrame(up_7d_map).stack().rename("upstream_rain_7d")
    up_merged = pd.concat([up_3d_df, up_7d_df], axis=1).reset_index()
    up_merged.columns = ["date_dt", "district_id", "upstream_rain_3d", "upstream_rain_7d"]
    df = df.merge(up_merged, on=["district_id", "date_dt"], how="left")
    df["upstream_rain_3d"] = df["upstream_rain_3d"].fillna(df["rain_3d"]).astype(np.float32)
    df["upstream_rain_7d"] = df["upstream_rain_7d"].fillna(df["rain_7d"]).astype(np.float32)

    # Seasonality (cyclical DOY + day within monsoon season May 1 -> Nov 30)
    doy = df["date_dt"].dt.day_of_year.to_numpy(dtype=np.float64)
    df["doy_sin"] = np.sin(2.0 * math.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2.0 * math.pi * doy / 365.25).astype(np.float32)
    df["day_of_monsoon"] = np.clip(doy - 120.0, 0.0, 215.0).astype(np.float32)

    return df
