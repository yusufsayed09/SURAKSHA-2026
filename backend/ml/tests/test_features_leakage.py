from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.datasets.build_landslide_susceptibility import SUSCEPTIBILITY_ALL_FEATURES
from ml.features.history import compute_rain_anomaly_percentile, fit_rainfall_climatology
from ml.features.rainfall import compute_strict_causal_rainfall_features


def test_no_future_leakage_in_rolling_rainfall() -> None:
    """
    CRITICAL ANTI-LEAKAGE TEST:
    Perturbing rainfall on day t and day t+1 MUST NOT change any feature computed for row date == t,
    nor any earlier date < t. Every feature on day t must depend STRICTLY on dates <= t-1.
    """
    dates = pd.date_range("2020-06-01", "2020-08-31", freq="D")
    rng = np.random.default_rng(42)
    base_df = pd.DataFrame(
        {
            "district_id": "ka-kodagu",
            "date": dates.strftime("%Y-%m-%d"),
            "precip_mm": rng.uniform(0.0, 60.0, size=len(dates)).round(1),
            "et0_mm": 3.5,
        }
    )

    f_orig = compute_strict_causal_rainfall_features(base_df)

    # Inject a massive extreme cloudburst spike on target day t (2020-07-15) AND t+1 (2020-07-16)
    perturbed = base_df.copy()
    mask_future = perturbed["date"] >= "2020-07-15"
    perturbed.loc[mask_future, "precip_mm"] = 999.0
    f_pert = compute_strict_causal_rainfall_features(perturbed)

    row_t_orig = f_orig[f_orig["date"] <= "2020-07-15"].reset_index(drop=True)
    row_t_pert = f_pert[f_pert["date"] <= "2020-07-15"].reset_index(drop=True)

    feature_cols = [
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
        "moisture_surplus_15d",
        "upstream_rain_3d",
        "upstream_rain_7d",
        "id_threshold_ratio",
    ]
    for col in feature_cols:
        assert np.allclose(row_t_orig[col].to_numpy(), row_t_pert[col].to_numpy(), atol=1e-6), (
            f"LEAKAGE DETECTED in feature '{col}'! Changing rain on date >= 2020-07-15 altered day <= 2020-07-15."
        )


def test_climatology_percentile_uses_train_years_only() -> None:
    """Climatology fit on training subset must remain invariant to validation/test extreme spikes."""
    dates_tr = pd.date_range("2015-06-01", "2018-09-30", freq="D")
    dates_te = pd.date_range("2019-06-01", "2019-09-30", freq="D")
    tr_df = pd.DataFrame(
        {
            "district_id": "ka-kodagu",
            "date": dates_tr.strftime("%Y-%m-%d"),
            "precip_mm": 12.0,
            "rain_3d": 36.0,
        }
    )
    te_df = pd.DataFrame(
        {
            "district_id": "ka-kodagu",
            "date": dates_te.strftime("%Y-%m-%d"),
            "precip_mm": 500.0,
            "rain_3d": 1500.0,
        }
    )
    clim_from_tr = fit_rainfall_climatology(tr_df)
    pct_te = compute_rain_anomaly_percentile(te_df.iloc[:5], tr_df)
    assert (pct_te == 1.0).all()
    assert float(clim_from_tr["clim_p95_daily_rain_mm"].iloc[0]) == pytest.approx(12.0, abs=1e-4)


def test_forbidden_leakage_columns_excluded_from_features() -> None:
    """Ensure post-event and coordinate columns are never in SUSCEPTIBILITY_ALL_FEATURES."""
    forbidden = {
        "latitude",
        "longitude",
        "district_id",
        "district",
        "event_date",
        "sources_agreed",
        "source_agreement_count",
        "severity_raw",
        "area_affected_sqkm",
        "human_fatality",
        "human_displaced",
    }
    overlap = forbidden & set(SUSCEPTIBILITY_ALL_FEATURES)
    assert not overlap, f"Forbidden leakage columns present in SUSCEPTIBILITY_ALL_FEATURES: {overlap}"
