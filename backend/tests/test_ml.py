from __future__ import annotations

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.db import Base, SessionLocal, engine
from app.main import (
    get_ml_flood_nowcast,
    get_ml_landslide_nowcast,
    get_ml_landslide_susceptibility,
    get_ml_models,
    get_risk_district,
    get_risk_map,
    health,
    post_ml_predict,
)
from app.ml.schemas import BatchPredictRequest, MLNowcastResponse
from app.models import PredictionLog


Base.metadata.create_all(bind=engine)


def test_health_includes_ml_engine_and_models() -> None:
    db = SessionLocal()
    try:
        body = health(db=db)
    finally:
        db.close()
    assert body["status"] == "ok"
    assert body["riskEngine"] in ("rules", "ml", "blend")
    assert "mlModels" in body
    assert set(body["mlModels"].keys()) == {
        "landslide_susceptibility",
        "landslide_nowcast",
        "flood_nowcast",
        "flood_onset_3d",
    }


def test_ml_models_metadata_endpoint() -> None:
    body = get_ml_models()
    assert "models" in body
    tasks = {m["task"] for m in body["models"]}
    assert {"landslide_susceptibility", "landslide_nowcast", "flood_nowcast", "flood_onset_3d"} <= tasks


def test_landslide_susceptibility_geojson_endpoint() -> None:
    body = get_ml_landslide_susceptibility(district="Kodagu", bbox=None)
    assert body["type"] == "FeatureCollection"
    assert len(body["features"]) > 0


def test_nowcast_endpoints_and_prediction_logging() -> None:
    db = SessionLocal()
    try:
        before_cnt = db.query(PredictionLog).count()

        b1 = get_ml_landslide_nowcast(district="Kodagu", date=None, db=db)
        MLNowcastResponse.model_validate(b1)
        assert 0.0 <= b1["probability"] <= 1.0
        assert b1["risk_level"] in ("low", "moderate", "high", "critical")
        assert len(b1["top_factors"]) > 0
        assert "model_version" in b1

        b2 = get_ml_flood_nowcast(district="Kolhapur", date=None, horizon=3, db=db)
        MLNowcastResponse.model_validate(b2)
        assert 0.0 <= b2["probability"] <= 1.0
        assert b2["horizon_days"] == 3
        assert len(b2["top_factors"]) > 0

        after_cnt = db.query(PredictionLog).count()
        assert after_cnt >= before_cnt + 2
    finally:
        db.close()


def test_batch_predict_and_rejection() -> None:
    models = get_ml_models()["models"]
    target = next(m for m in models if m["task"] == "flood_nowcast")

    req_ok = BatchPredictRequest(task="flood_nowcast", records=[{"rain_3d": 45.0, "rain_7d": 120.0}])
    res_ok = post_ml_predict(req_ok)
    assert res_ok["count"] == 1
    assert target["version"] == res_ok["model_version"]

    req_bad = BatchPredictRequest(task="flood_nowcast", records=[{"rain_3d": 1e12}])
    with pytest.raises(HTTPException) as exc_info:
        post_ml_predict(req_bad)
    assert exc_info.value.status_code == 422

    with pytest.raises(ValidationError):
        BatchPredictRequest(task="flood_nowcast", records=[])


def test_risk_endpoints_support_rules_and_blend_modes() -> None:
    db = SessionLocal()
    try:
        d_blend = get_risk_district(district="Kodagu", engine_mode="blend", db=db)
        assert len(d_blend) == 1
        assert d_blend[0]["engineUsed"] in ("blend", "rules_fallback")

        d_rules = get_risk_district(district="Kodagu", engine_mode="rules", db=db)
        assert d_rules[0]["engineUsed"] == "rules"

        d_map = get_risk_map(district="Wayanad", engine_mode="blend", db=db)
        assert d_map["type"] == "FeatureCollection"
    finally:
        db.close()


def test_app_starts_when_ml_packages_raise_importerror() -> None:
    import json
    import subprocess
    import sys

    code = (
        "import json, sys; "
        "sys.modules['app.ml.service'] = None; "
        "import app.main as m; "
        "from app.db import SessionLocal; "
        "db = SessionLocal(); "
        "h = m.health(db=db); "
        "r = m.get_risk_district(district='Kodagu', engine_mode='blend', db=db); "
        "db.close(); "
        "ml_paths = [route.path for route in m.app.routes if getattr(route, 'path', '').startswith('/api/ml')]; "
        "print(json.dumps({'mlAvailable': m._ML_AVAILABLE, 'status': h['status'], 'mlModels': h['mlModels'], 'mlPaths': ml_paths, 'riskCount': len(r)}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["mlAvailable"] is False
    assert payload["status"] == "ok"
    assert payload["mlModels"] == {}
    assert payload["mlPaths"] == []
    assert payload["riskCount"] == 1
