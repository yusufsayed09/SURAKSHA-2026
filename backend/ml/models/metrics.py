from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across uniformly spaced probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not mask.any():
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 4)


def evaluate_predictions(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (yp >= threshold).astype(np.int32)

    n_total = int(len(yt))
    n_pos = int(yt.sum())
    n_neg = n_total - n_pos
    no_skill_pr = round(float(n_pos / n_total), 5) if n_total > 0 else 0.0

    pr_auc = float(average_precision_score(yt, yp, sample_weight=sample_weight)) if n_pos > 0 and n_neg > 0 else no_skill_pr
    roc_auc = float(roc_auc_score(yt, yp, sample_weight=sample_weight)) if n_pos > 0 and n_neg > 0 else 0.5

    tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()
    tp, fp, tn, fn = int(tp), int(fp), int(tn), int(fn)

    rec = float(recall_score(yt, y_pred, zero_division=0))
    prec = float(precision_score(yt, y_pred, zero_division=0))
    f1 = float(f1_score(yt, y_pred, zero_division=0))
    f2 = float(fbeta_score(yt, y_pred, beta=2.0, zero_division=0))
    mcc = float(matthews_corrcoef(yt, y_pred)) if (tp + fp) > 0 and (tp + fn) > 0 and (tn + fp) > 0 and (tn + fn) > 0 else 0.0
    bal_acc = float(balanced_accuracy_score(yt, y_pred)) if n_pos > 0 and n_neg > 0 else 0.5

    far = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0          # False Alarm Ratio (hazard std)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0          # False Positive Rate
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0 # Critical Success Index

    brier = float(brier_score_loss(yt, yp, sample_weight=sample_weight)) if n_total > 0 else 0.0
    p_base = float(yt.mean()) if n_total > 0 else 0.0
    brier_clim = p_base * (1.0 - p_base)
    bss = float(1.0 - (brier / brier_clim)) if brier_clim > 1e-8 else 0.0
    ece = compute_ece(yt, yp)

    return {
        "n_total": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": round(float(threshold), 4),
        "no_skill_pr_auc": no_skill_pr,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "mcc": round(mcc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "far": round(far, 4),
        "fpr": round(fpr, 4),
        "csi": round(csi, 4),
        "brier": round(brier, 4),
        "brier_skill_score": round(bss, 4),
        "ece": ece,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% percentile bootstrap confidence intervals for headline metrics."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_prob, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(yt)
    if n < 10 or yt.sum() < 2 or (n - yt.sum()) < 2:
        return {}

    samples: dict[str, list[float]] = {k: [] for k in ("pr_auc", "roc_auc", "recall", "precision", "f1", "brier")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pb = yp[idx]
        m = evaluate_predictions(yb, pb, threshold=threshold)
        for k in samples:
            samples[k].append(m[k])

    cis: dict[str, list[float]] = {}
    for k, vals in samples.items():
        if len(vals) >= 20:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            cis[k] = [round(float(lo), 4), round(float(hi), 4)]
    return cis


def compute_susceptibility_capture_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """
    Compute prediction-rate / success-rate capture curve metrics for Task A susceptibility:
    % of real landslides captured inside top 10% and top 20% highest-probability area, plus capture curve AUC.
    """
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) == 0 or yt.sum() == 0:
        return {"capture_top10_pct": 0.0, "capture_top20_pct": 0.0, "capture_curve_auc": 0.5}

    order = np.argsort(-yp)
    sorted_y = yt[order]
    cum_pos = np.cumsum(sorted_y) / float(yt.sum())
    n = len(yt)
    area_frac = np.arange(1, n + 1) / float(n)

    idx10 = min(n - 1, max(0, int(round(0.10 * n)) - 1))
    idx20 = min(n - 1, max(0, int(round(0.20 * n)) - 1))
    auc_curve = float(np.trapezoid(cum_pos, area_frac))
    return {
        "capture_top10_pct": round(float(cum_pos[idx10]) * 100.0, 2),
        "capture_top20_pct": round(float(cum_pos[idx20]) * 100.0, 2),
        "capture_curve_auc": round(auc_curve, 4),
    }
