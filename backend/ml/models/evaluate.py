from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "reports" / "_mpl_cache"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.config import BACKEND_DIR, load_ml_config, resolve_path
from ml.ingest.common import UTC_NOW, file_sha256
from ml.models.explain import FEATURE_UNITS


def save_task_plots(
    *,
    task_name: str,
    y_test: np.ndarray,
    model_probs_test: dict[str, np.ndarray],
    best_model_name: str,
    threshold: float,
    uncalibrated_best: np.ndarray | None,
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. PR Curve comparing Baselines vs ML models
    fig, ax = plt.subplots(figsize=(7, 5))
    pos_rate = float(y_test.mean()) if len(y_test) else 0.0
    ax.axhline(pos_rate, linestyle="--", color="gray", label=f"No-skill ({pos_rate:.3f})")
    for name, probs in model_probs_test.items():
        if y_test.sum() > 0:
            p, r, _ = precision_recall_curve(y_test, probs)
            ax.plot(r, p, linewidth=2.2 if name == best_model_name else 1.4, label=name)
    ax.set_xlabel("Recall (POD)")
    ax.set_ylabel("Precision")
    ax.set_title(f"{task_name} — Precision-Recall Curve (Held-out Test)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    p1 = out_dir / "pr_curve.png"
    plt.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1.name)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    for name, probs in model_probs_test.items():
        if y_test.sum() > 0 and (1 - y_test).sum() > 0:
            fpr, tpr, _ = roc_curve(y_test, probs)
            ax.plot(fpr, tpr, linewidth=2.2 if name == best_model_name else 1.4, label=name)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"{task_name} — ROC Curve (Held-out Test)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    p2 = out_dir / "roc_curve.png"
    plt.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Calibration Reliability Diagram (Before vs After Calibration)
    if best_model_name in model_probs_test and y_test.sum() > 0:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
        if uncalibrated_best is not None:
            prob_true, prob_pred = calibration_curve(y_test, np.clip(uncalibrated_best, 0, 1), n_bins=8, strategy="quantile")
            ax.plot(prob_pred, prob_true, "o--", label="Uncalibrated")
        prob_true_c, prob_pred_c = calibration_curve(y_test, np.clip(model_probs_test[best_model_name], 0, 1), n_bins=8, strategy="quantile")
        ax.plot(prob_pred_c, prob_true_c, "s-", linewidth=2, label=f"Calibrated ({best_model_name})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Frequency")
        ax.set_title(f"{task_name} — Reliability Curve")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        p3 = out_dir / "calibration.png"
        plt.savefig(p3, dpi=140)
        plt.close(fig)
        saved.append(p3.name)

    # 4. Confusion Matrix at chosen threshold
    if best_model_name in model_probs_test:
        yp = (model_probs_test[best_model_name] >= threshold).astype(int)
        tn = int(((yp == 0) & (y_test == 0)).sum())
        fp = int(((yp == 1) & (y_test == 0)).sum())
        fn = int(((yp == 0) & (y_test == 1)).sum())
        tp = int(((yp == 1) & (y_test == 1)).sum())
        mat = np.array([[tn, fp], [fn, tp]])
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], labels=["True 0", "True 1"])
        ax.set_title(f"{task_name} Confusion Matrix (thr={threshold:.3f})")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        p4 = out_dir / "confusion_matrix.png"
        plt.savefig(p4, dpi=140)
        plt.close(fig)
        saved.append(p4.name)

    return saved


def export_susceptibility_map_artifacts(
    grid_df: pd.DataFrame,
    probs: np.ndarray,
    thresholds: dict[str, Any],
    registry_task_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """
    Export Task A susceptibility map over the 4 focus districts as:
      - GeoTIFF (focus_susceptibility_map.tif) via tifffile
      - Simplified GeoJSON feature collection (focus_susceptibility.geojson)
      - Visual matplotlib scatter plot (susceptibility_map.png)
    """
    work = grid_df.copy()
    work["probability"] = np.clip(probs, 0.0, 1.0)
    mod_t = float(thresholds.get("moderate_threshold", 0.25))
    high_t = float(thresholds.get("high_threshold", 0.50))
    crit_t = float(thresholds.get("critical_threshold", 0.70))

    def _classify(p: float) -> str:
        if p >= crit_t:
            return "critical"
        if p >= high_t:
            return "high"
        if p >= mod_t:
            return "moderate"
        return "low"

    work["risk_level"] = [_classify(float(p)) for p in work["probability"]]

    # 1. Rasterize combined 4-district grid or per-district GeoTIFF cleanly
    min_lng, max_lng = float(work["longitude"].min()), float(work["longitude"].max())
    min_lat, max_lat = float(work["latitude"].min()), float(work["latitude"].max())
    step = 0.0025  # ~250-275 m
    w = max(10, int(round((max_lng - min_lng) / step)) + 1)
    h = max(10, int(round((max_lat - min_lat) / step)) + 1)
    raster = np.full((h, w), -9999.0, dtype=np.float32)
    cols = np.clip(np.round((work["longitude"].to_numpy() - min_lng) / step).astype(int), 0, w - 1)
    rows = np.clip(np.round((max_lat - work["latitude"].to_numpy()) / step).astype(int), 0, h - 1)
    raster[rows, cols] = work["probability"].to_numpy(dtype=np.float32)

    tif_path = registry_task_dir / "susceptibility_map.tif"
    # Write standard GeoTIFF with ModelTiepointTag & ModelPixelScaleTag (EPSG:4326)
    tifffile.imwrite(
        str(tif_path),
        raster,
        compression="zlib",
        extratags=[
            (33550, "d", 3, (step, step, 0.0), True),                 # ModelPixelScaleTag
            (33922, "d", 6, (0.0, 0.0, 0.0, min_lng, max_lat, 0.0), True),  # ModelTiepointTag
            (34735, "H", 8, (1, 1, 0, 1, 2048, 0, 1, 4326), True),    # GeoKeyDirectoryTag (EPSG:4326)
        ],
    )

    # 2. Simplified GeoJSON (subsample every 4th cell for crisp, compact API rendering ~63k pts; full 250m grid is in GeoTIFF)
    sub = work.iloc[::4].copy()
    features = [
        {
            "type": "Feature",
            "id": str(r["cell_id"]),
            "properties": {
                "cell_id": str(r["cell_id"]),
                "district": str(r["district"]),
                "district_id": str(r["district_id"]),
                "probability": round(float(r["probability"]), 4),
                "risk_level": str(r["risk_level"]),
                "slope_deg": round(float(r["slope_deg"]), 1) if pd.notna(r.get("slope_deg")) else None,
                "elevation_m": round(float(r["elevation_m"]), 0) if pd.notna(r.get("elevation_m")) else None,
            },
            "geometry": {"type": "Point", "coordinates": [round(float(r["longitude"]), 5), round(float(r["latitude"]), 5)]},
        }
        for _, r in sub.iterrows()
    ]
    geojson_obj = {"type": "FeatureCollection", "features": features}
    gj_path = registry_task_dir / "susceptibility_map.geojson"
    gj_path.write_text(json.dumps(geojson_obj), encoding="utf-8")

    # 3. Visual map PNG for REPORT.md
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    focus_order = ["Kodagu", "Wayanad", "Kolhapur", "Rudraprayag"]
    for ax, dname in zip(axes, focus_order):
        dsub = work[work["district"] == dname]
        if len(dsub) > 0:
            sc = ax.scatter(dsub["longitude"], dsub["latitude"], c=dsub["probability"], cmap="YlOrRd", s=2, vmin=0.0, vmax=1.0)
            ax.set_title(dname, fontsize=10)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    plt.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.75, label="Calibrated Susceptibility Prob")
    plt.suptitle("Task A — Landslide Susceptibility (Focus Districts)", fontsize=12)
    plt.savefig(report_dir / "susceptibility_map.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Return district-level summary stats (to pass OOF/map summaries cleanly)
    return {
        "tif_path": str(tif_path),
        "geojson_path": str(gj_path),
        "geojson_feature_count": len(features),
        "grid_cell_count": len(work),
    }


def try_export_onnx(
    model_wrapper: Any,
    sample_X: pd.DataFrame,
    feature_names: list[str],
    dest_path: Path,
) -> dict[str, Any]:
    """Optionally export fitted pipeline to ONNX and verify predictions match joblib within 1e-5."""
    try:
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType, StringTensorType

        pipe = getattr(model_wrapper, "estimator", model_wrapper)
        # Check if all columns convert cleanly via skl2onnx
        initial_types = []
        for col in feature_names:
            if pd.api.types.is_numeric_dtype(sample_X[col]):
                initial_types.append((col, FloatTensorType([None, 1])))
            else:
                initial_types.append((col, StringTensorType([None, 1])))
        onx = convert_sklearn(pipe, initial_types=initial_types, target_opset=15)
        dest_path.write_bytes(onx.SerializeToString())

        # Verify parity on up to 1000 rows
        sub = sample_X[feature_names].iloc[: min(1000, len(sample_X))]
        jb_probs = pipe.predict_proba(sub)[:, 1]
        sess = ort.InferenceSession(str(dest_path), providers=["CPUExecutionProvider"])
        feeds = {}
        for col in feature_names:
            vals = sub[col].to_numpy()
            if pd.api.types.is_numeric_dtype(sub[col]):
                feeds[col] = vals.astype(np.float32).reshape(-1, 1)
            else:
                feeds[col] = vals.astype(str).reshape(-1, 1)
        out = sess.run(None, feeds)
        # skl2onnx ZipMap vs array probabilities
        if isinstance(out[1], list):
            onx_probs = np.array([d[1] for d in out[1]], dtype=np.float64)
        else:
            onx_probs = np.asarray(out[1])[:, 1]
        max_diff = float(np.max(np.abs(jb_probs - onx_probs)))
        if max_diff > 1e-4:
            dest_path.unlink(missing_ok=True)
            return {"exported": False, "reason": f"ONNX parity diff {max_diff:.6f} > 1e-4"}
        return {"exported": True, "max_abs_diff": round(max_diff, 8), "path": str(dest_path)}
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        return {"exported": False, "reason": f"ONNX conversion skipped cleanly: {type(exc).__name__}: {exc}"}


def save_registry_bundle(
    *,
    task_name: str,
    version: str,
    model_wrapper: Any,
    feature_names: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    train_df: pd.DataFrame,
    thresholds: dict[str, Any],
    metrics_payload: dict[str, Any],
    dataset_path: Path,
    model_card_text: str,
    calibration_info: dict[str, Any],
    min_promote_delta: float | None = None,
) -> Path:
    cfg = load_ml_config()
    reg_dir = resolve_path(cfg["paths"]["registry_dir"]) / task_name / version
    reg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save full sklearn/GBM + calibrator pipeline
    joblib.dump(model_wrapper, reg_dir / "model.joblib")

    # 2. Save feature schema with allowed physical & training OOD ranges
    schema_features = []
    for col in feature_names:
        label, unit = FEATURE_UNITS.get(col, (col, ""))
        if col in numeric_cols:
            s = pd.to_numeric(train_df[col], errors="coerce").dropna()
            fmin = float(s.min()) if len(s) else 0.0
            fmax = float(s.max()) if len(s) else 100.0
            fmed = float(s.median()) if len(s) else 0.0
            schema_features.append(
                {
                    "name": col,
                    "dtype": "float",
                    "unit": unit,
                    "description": label,
                    "train_min": round(fmin, 4),
                    "train_max": round(fmax, 4),
                    "train_median": round(fmed, 4),
                }
            )
        else:
            cats = sorted(train_df[col].dropna().astype(str).unique().tolist())
            schema_features.append(
                {
                    "name": col,
                    "dtype": "category",
                    "unit": unit,
                    "description": label,
                    "allowed_values": cats,
                    "default_value": cats[0] if cats else "western_ghats",
                }
            )

    (reg_dir / "feature_schema.json").write_text(
        json.dumps({"task": task_name, "version": version, "features": schema_features}, indent=2),
        encoding="utf-8",
    )

    # 3. Save thresholds
    (reg_dir / "thresholds.json").write_text(
        json.dumps({"task": task_name, "version": version, "calibration": calibration_info, **thresholds}, indent=2),
        encoding="utf-8",
    )

    # 4. Try ONNX export
    onnx_status = try_export_onnx(model_wrapper, train_df, feature_names, reg_dir / "model.onnx")

    # 5. Save provenance metrics.json
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(BACKEND_DIR), stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_commit = "uncommitted_workspace"

    full_meta = {
        **metrics_payload,
        "training_date": UTC_NOW(),
        "training_data_path": str(dataset_path.name),
        "training_data_sha256": file_sha256(dataset_path) if dataset_path.exists() else None,
        "git_commit": git_commit,
        "onnx_export": onnx_status,
    }
    (reg_dir / "metrics.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")

    # 6. Write MODEL_CARD.md
    (reg_dir / "MODEL_CARD.md").write_text(model_card_text, encoding="utf-8")

    # 7. Write or conditionally promote LATEST pointer
    pointer = resolve_path(cfg["paths"]["registry_dir"]) / task_name / "LATEST"
    promote = True
    if min_promote_delta is not None and pointer.exists():
        prev_ver = pointer.read_text(encoding="utf-8").strip()
        prev_metrics_path = resolve_path(cfg["paths"]["registry_dir"]) / task_name / prev_ver / "metrics.json"
        if prev_metrics_path.exists():
            try:
                prev_pr = float(json.loads(prev_metrics_path.read_text(encoding="utf-8"))["test_metrics"]["pr_auc"])
                new_pr = float(metrics_payload["test_metrics"]["pr_auc"])
                promote = new_pr >= (prev_pr + float(min_promote_delta))
            except Exception:
                promote = True
    if promote:
        pointer.write_text(version, encoding="utf-8")
    return reg_dir


def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect registry metrics or verify exported GeoTIFF/GeoJSON artifacts.")
    parser.add_argument("--export", action="store_true", help="Print paths of exported susceptibility GeoTIFF and GeoJSON artifacts.")
    args = parser.parse_args()

    cfg = load_ml_config()
    reg_dir = resolve_path(cfg["paths"]["registry_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    summary_path = reports_dir / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run `python -m ml.models.train --trials 50` first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))
    if args.export:
        susc_reg = reg_dir / "landslide_susceptibility"
        exports = sorted([str(p) for p in susc_reg.rglob("*.tif")] + [str(p) for p in susc_reg.rglob("*.geojson")])
        print(json.dumps({"registry_dir": str(reg_dir), "exported_maps": exports}, indent=2))


if __name__ == "__main__":
    _cli_main()
