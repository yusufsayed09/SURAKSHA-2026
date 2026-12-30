from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from app.ml.service import TASK_NAMES, get_ml_service
from ml.config import load_ml_config, resolve_path


@pytest.mark.parametrize("task_name", TASK_NAMES)
def test_registry_bundle_complete_and_valid(task_name: str) -> None:
    cfg = load_ml_config()
    reg_root = resolve_path(cfg["paths"]["registry_dir"]) / task_name
    latest_file = reg_root / "LATEST"
    assert latest_file.exists(), f"Missing LATEST pointer for {task_name}"
    ver = latest_file.read_text(encoding="utf-8").strip()
    bundle_dir = reg_root / ver
    for fname in ("model.joblib", "feature_schema.json", "thresholds.json", "metrics.json", "MODEL_CARD.md"):
        assert (bundle_dir / fname).exists(), f"Missing {fname} in {bundle_dir}"

    schema = json.loads((bundle_dir / "feature_schema.json").read_text(encoding="utf-8"))
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(schema["features"]) > 0
    assert math.isfinite(float(metrics["test_metrics"]["pr_auc"]))


def test_schema_validation_missing_ood_and_nonphysical() -> None:
    svc = get_ml_service()
    bundle = svc.get_bundle("flood_nowcast")
    assert bundle is not None

    # 1. Missing inputs -> fills train_median cleanly and flags inputs_complete=False
    df_missing, ood_missing, complete = bundle.validate_and_align([{}])
    assert complete is False
    assert len(df_missing) == 1
    assert ood_missing == [[]]

    # 2. Out-of-training range (but physically valid) -> flags OOD feature without crashing
    sample = {
        f["name"]: (f["train_median"] if f["dtype"] == "float" else f.get("default_value", "western_ghats"))
        for f in bundle.schema["features"]
    }
    first_num = next(f for f in bundle.schema["features"] if f["dtype"] == "float")
    sample[first_num["name"]] = float(first_num["train_max"]) + 5000.0
    _, ood_flags, complete2 = bundle.validate_and_align([sample])
    assert complete2 is True
    assert first_num["name"] in ood_flags[0]

    # 3. Non-physical / NaN extreme -> raises ValueError (HTTP 422 in endpoint)
    bad = dict(sample)
    bad[first_num["name"]] = 1e12
    with pytest.raises(ValueError):
        bundle.validate_and_align([bad])


@pytest.mark.parametrize("task_name", TASK_NAMES)
def test_golden_input_deterministic_prediction(task_name: str) -> None:
    svc = get_ml_service()
    bundle = svc.get_bundle(task_name)
    assert bundle is not None

    golden_rec = {
        f["name"]: (float(f["train_median"]) if f["dtype"] == "float" else str(f.get("default_value", "western_ghats")))
        for f in bundle.schema["features"]
    }
    res1 = svc.predict_batch(task_name, [golden_rec])
    res2 = svc.predict_batch(task_name, [golden_rec])

    p1 = res1["predictions"][0]["probability"]
    p2 = res2["predictions"][0]["probability"]
    assert 0.0 <= p1 <= 1.0
    assert np.isclose(p1, p2, atol=1e-9)
    assert res1["predictions"][0]["risk_level"] in ("low", "moderate", "high", "critical")


def test_training_reports_and_leakage_audit_exist() -> None:
    cfg = load_ml_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    for fname in ("training_summary.json", "data_quality.md", "leakage_audit.md"):
        assert (reports_dir / fname).exists(), f"Missing report {fname}"
    for task in TASK_NAMES:
        assert (reports_dir / task / "REPORT.md").exists()
        assert (reports_dir / task / "shap_summary.png").exists()


def test_retrain_semver_bump(tmp_path: Path) -> None:
    from ml.models.retrain import _next_semver

    (tmp_path / "flood_nowcast" / "v1.0.0").mkdir(parents=True)
    (tmp_path / "flood_nowcast" / "v1.2.3").mkdir(parents=True)
    assert _next_semver(tmp_path) == "v1.2.4"
