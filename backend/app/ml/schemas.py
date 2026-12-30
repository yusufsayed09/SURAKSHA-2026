from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class TopFactorItem(BaseModel):
    feature: str
    value: Any
    unit: str | None = None
    contribution: float
    text: str


class MLNowcastResponse(BaseModel):
    district: str
    district_id: str
    date: str
    hazard: str
    horizon_days: int = 1
    probability: float
    risk_level: Literal["low", "moderate", "high", "critical"]
    threshold: float
    top_factors: list[TopFactorItem]
    model_version: str
    data_timestamp: str
    inputs_complete: bool
    out_of_distribution: bool = False
    ood_features: list[str] = Field(default_factory=list)
    engine_used: str = "ml"
    disclaimer: str


class BatchPredictRequest(BaseModel):
    task: Literal["landslide_susceptibility", "landslide_nowcast", "flood_nowcast", "flood_onset_3d"]
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


class BatchPredictItem(BaseModel):
    index: int
    probability: float
    risk_level: Literal["low", "moderate", "high", "critical"]
    threshold: float
    top_factors: list[TopFactorItem]
    out_of_distribution: bool
    ood_features: list[str]


class BatchPredictResponse(BaseModel):
    task: str
    model_version: str
    count: int
    predictions: list[BatchPredictItem]
    disclaimer: str
