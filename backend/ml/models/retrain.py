from __future__ import annotations

import argparse
import json
import re

from ml.config import load_ml_config, resolve_path
from ml.datasets.build_flood_nowcast import run_build_flood_nowcast
from ml.datasets.build_landslide_nowcast import run_build_landslide_nowcast
from ml.datasets.build_landslide_susceptibility import run_build_landslide_susceptibility
from ml.datasets.clean_events import run_clean_and_audit
from ml.ingest.run_ingest import run_all_ingest
from ml.models.train import run_all_training


def _next_semver(reg_root) -> str:
    """Inspect existing vX.Y.Z directories under registry and bump patch version."""
    max_tuple = (1, 0, 0)
    if reg_root.exists():
        for p in reg_root.glob("*/*"):
            m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", p.name)
            if m:
                t = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                if t > max_tuple:
                    max_tuple = t
    return f"v{max_tuple[0]}.{max_tuple[1]}.{max_tuple[2] + 1}"


def retrain_pipeline(*, refresh_data: bool = False, n_trials: int = 50, min_promote_delta: float = 0.005) -> dict:
    """
    End-to-end reproducible retraining script (`python -m ml.models.retrain`):
    Ingest -> Clean -> Build Task A/B/C Datasets -> Tune & Train -> Calibrate & Ensemble ->
    Export candidate bundle (bumped semver) and update `LATEST` only if held-out PR-AUC improves >= 0.005.
    """
    cfg = load_ml_config()
    reg_root = resolve_path(cfg["paths"]["registry_dir"])
    candidate_ver = _next_semver(reg_root)

    ingest_res = run_all_ingest(refresh=refresh_data)
    clean_res = run_clean_and_audit()
    ds_a = run_build_landslide_susceptibility()
    ds_b = run_build_landslide_nowcast()
    ds_c = run_build_flood_nowcast()
    train_res = run_all_training(
        n_trials=n_trials,
        version=candidate_ver,
        min_promote_delta=min_promote_delta,
    )

    promotion = {}
    for task in train_res:
        ptr = reg_root / task / "LATEST"
        latest_ver = ptr.read_text(encoding="utf-8").strip() if ptr.exists() else None
        promotion[task] = {
            "candidate_version": candidate_ver,
            "active_latest": latest_ver,
            "promoted": latest_ver == candidate_ver,
        }

    return {
        "ingest": ingest_res,
        "clean": clean_res,
        "datasets": {"susceptibility": ds_a, "landslide_nowcast": ds_b, "flood_nowcast": ds_c},
        "training": {
            k: {
                "best_model": v["best_model"],
                "cv_pr_auc": v["cv_pr_auc"],
                "test_pr_auc": v["test_metrics"]["pr_auc"],
            }
            for k, v in train_res.items()
        },
        "promotion": promotion,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-run full SURAKSHA ML pipeline.")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--min-promote-delta", type=float, default=0.005)
    args = parser.parse_args()
    out = retrain_pipeline(
        refresh_data=args.refresh_data,
        n_trials=args.trials,
        min_promote_delta=args.min_promote_delta,
    )
    print(json.dumps(out, indent=2))
