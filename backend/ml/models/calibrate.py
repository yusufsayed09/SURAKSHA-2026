from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, fbeta_score, recall_score

from ml.models.metrics import compute_ece


class ProbabilityCalibrator(BaseEstimator, ClassifierMixin):
    """
    Lightweight probability calibrator fit strictly on validation / out-of-fold predictions.
    Supports 'platt' (sigmoid logistic scaling) or 'isotonic'.
    """

    def __init__(self, method: str = "platt") -> None:
        self.method = method
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.int32)
        if self.method == "isotonic" and len(np.unique(y)) > 1:
            self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self._iso.fit(p, y)
        else:
            self.method = "platt"
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            self._platt = LogisticRegression(C=1.0, max_iter=500)
            if len(np.unique(y)) > 1:
                self._platt.fit(logits, y)
            else:
                self._platt = None
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic" and self._iso is not None:
            return np.clip(self._iso.predict(p), 0.0, 1.0)
        if self._platt is not None:
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            return np.clip(self._platt.predict_proba(logits)[:, 1], 0.0, 1.0)
        return p


class CalibratedModelWrapper(BaseEstimator, ClassifierMixin):
    """Pairs any sklearn/GBM fitted Pipeline with a post-hoc validation-fitted ProbabilityCalibrator."""

    classes_ = np.array([0, 1], dtype=np.int32)

    def __init__(self, estimator: Any, calibrator: ProbabilityCalibrator | None = None) -> None:
        self.estimator = estimator
        self.calibrator = calibrator

    def fit(self, X: Any = None, y: Any = None) -> "CalibratedModelWrapper":
        return self

    def predict_raw_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self.predict_raw_proba(X)
        cal = self.calibrator.transform(raw) if self.calibrator is not None else raw
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int32)


def select_best_calibrator(
    oof_raw_probs: np.ndarray,
    oof_y: np.ndarray,
) -> tuple[ProbabilityCalibrator, dict[str, Any]]:
    """Compare uncalibrated, Platt (sigmoid), and Isotonic calibration on out-of-fold validation data."""
    p = np.clip(np.asarray(oof_raw_probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(oof_y, dtype=np.int32)

    raw_brier = float(brier_score_loss(y, p))
    raw_ece = compute_ece(y, p)

    platt = ProbabilityCalibrator("platt").fit(p, y)
    p_platt = platt.transform(p)
    brier_platt = float(brier_score_loss(y, p_platt))
    ece_platt = compute_ece(y, p_platt)

    iso = ProbabilityCalibrator("isotonic").fit(p, y)
    p_iso = iso.transform(p)
    brier_iso = float(brier_score_loss(y, p_iso))
    ece_iso = compute_ece(y, p_iso)

    if brier_iso <= brier_platt and len(y) >= 300:
        chosen, chosen_name, chosen_brier, chosen_ece = iso, "isotonic", brier_iso, ece_iso
    else:
        chosen, chosen_name, chosen_brier, chosen_ece = platt, "platt", brier_platt, ece_platt

    info = {
        "chosen_method": chosen_name,
        "before_brier": round(raw_brier, 4),
        "before_ece": raw_ece,
        "after_brier": round(chosen_brier, 4),
        "after_ece": chosen_ece,
        "platt_brier": round(brier_platt, 4),
        "isotonic_brier": round(brier_iso, 4),
    }
    return chosen, info


def select_operating_thresholds(
    y_val: np.ndarray,
    p_val: np.ndarray,
    *,
    recall_target: float = 0.85,
) -> dict[str, Any]:
    """
    Choose decision thresholds strictly on validation probabilities:
      - `critical_threshold`: highest precision achieving recall >= recall_target (or best F2 if unachievable at >0 precision)
      - `high_threshold`, `moderate_threshold`: quantile/score cuts matching Low / Moderate / High / Critical tiers.
    """
    y = np.asarray(y_val, dtype=np.int32)
    p = np.asarray(p_val, dtype=np.float64)
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.95, 95), np.quantile(p, np.linspace(0.05, 0.99, 50))]))
    grid = np.sort(grid[(grid > 0.0) & (grid < 1.0)])

    best_f2 = -1.0
    best_f2_thr = float(np.median(p))
    best_recall_thr = None
    best_recall_prec = -1.0

    for thr in grid:
        pred = (p >= thr).astype(np.int32)
        if pred.sum() == 0:
            continue
        rec = float(recall_score(y, pred, zero_division=0))
        tp = int(((pred == 1) & (y == 1)).sum())
        prec = tp / float(pred.sum())
        f2 = float(fbeta_score(y, pred, beta=2.0, zero_division=0))
        if f2 > best_f2:
            best_f2 = f2
            best_f2_thr = float(thr)
        if rec >= recall_target and prec >= best_recall_prec:
            best_recall_prec = prec
            best_recall_thr = float(thr)

    op_thr = best_f2_thr
    crit_thr = best_recall_thr if best_recall_thr is not None else min(0.85, op_thr)
    high_thr = max(op_thr, crit_thr * 0.75)
    mod_thr = max(0.05, min(high_thr * 0.5, float(np.percentile(p, 50))))

    return {
        "operating_threshold": round(float(op_thr), 4),
        "critical_threshold": round(float(max(crit_thr, op_thr)), 4) if best_recall_thr is None else round(float(best_recall_thr), 4),
        "high_threshold": round(float(high_thr), 4),
        "moderate_threshold": round(float(mod_thr), 4),
        "best_val_f2_threshold": round(float(best_f2_thr), 4),
        "recall_target": recall_target,
        "recall_target_met": best_recall_thr is not None,
    }
