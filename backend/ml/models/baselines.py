from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def rule_based_risk_score_susceptibility(df: pd.DataFrame) -> np.ndarray:
    """
    Existing SURAKSHA rule-based score adapted linearly to static susceptibility features (0..1):
    Combines terrain slope (0..30 deg), river proximity, and long-term climatology rainfall.
    """
    slope = df.get("slope_deg", pd.Series(10.0, index=df.index)).fillna(10.0).to_numpy(dtype=np.float64)
    river = df.get("dist_to_river_km", pd.Series(3.0, index=df.index)).fillna(3.0).to_numpy(dtype=np.float64)
    clim = df.get("clim_p95_daily_rain_mm", pd.Series(40.0, index=df.index)).fillna(40.0).to_numpy(dtype=np.float64)

    slope_sub = np.clip(slope / 28.0, 0.05, 1.0)
    river_sub = np.where(river <= 0.5, 0.95, np.where(river <= 1.5, 0.80, np.where(river <= 3.0, 0.55, 0.25)))
    rain_sub = np.clip(clim / 90.0, 0.1, 1.0)
    score = 0.40 * slope_sub + 0.35 * rain_sub + 0.25 * river_sub
    return np.clip(score, 0.0, 1.0)


def rule_based_risk_score_dynamic(df: pd.DataFrame, *, hazard: str = "landslide") -> np.ndarray:
    """
    Existing SURAKSHA rule-based score evaluated purely on causal features:
    uses rain_d1 (proxy for 24h), rain_3d (proxy for 72h), district slope/river summaries.
    """
    r24 = df.get("rain_d1", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(dtype=np.float64)
    r72 = df.get("rain_3d", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(dtype=np.float64)
    thresh24 = 85.0
    thresh72 = 170.0
    rain_sub = np.clip((r24 / thresh24) * 0.6 + (r72 / thresh72) * 0.4, 0.0, 1.0)

    if hazard == "flood":
        low_pct = df.get("dist_low_lying_hand_lt5m_pct", pd.Series(25.0, index=df.index)).fillna(25.0).to_numpy(dtype=np.float64)
        dfsi = df.get("dfsi_score", pd.Series(2.0, index=df.index)).fillna(2.0).to_numpy(dtype=np.float64)
        score = 0.45 * rain_sub + 0.30 * np.clip(low_pct / 50.0, 0.0, 1.0) + 0.25 * np.clip(dfsi / 10.0, 0.0, 1.0)
    else:
        slope = df.get("dist_slope_mean_deg", pd.Series(10.0, index=df.index)).fillna(10.0).to_numpy(dtype=np.float64)
        score = 0.55 * rain_sub + 0.45 * np.clip(slope / 25.0, 0.05, 1.0)
    return np.clip(score, 0.0, 1.0)


def caine_id_threshold_prob(df: pd.DataFrame) -> np.ndarray:
    """
    Classic Rainfall Intensity-Duration (Caine 1980) empirical threshold baseline:
    sigmoid mapping around id_threshold_ratio == 1.0.
    """
    ratio = df.get("id_threshold_ratio", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-3.0 * (ratio - 0.6)))


def prune_collinear_numeric(X_train: pd.DataFrame, numeric_cols: list[str], threshold: float = 0.95) -> list[str]:
    """Identify highly collinear numeric features (|r| > 0.95) strictly inside training fold."""
    sub = X_train[numeric_cols].copy()
    sub = sub.fillna(sub.median(numeric_only=True)).fillna(0.0)
    corr = sub.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = {col for col in upper.columns if (upper[col] > threshold).any()}
    return [c for c in numeric_cols if c not in to_drop]


def build_logistic_baseline_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 42,
) -> Pipeline:
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("num", num_pipe, numeric_cols)]
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
