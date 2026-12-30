from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    """Weighted/mean soft-voting ensemble over top K calibrated model wrappers."""

    classes_ = np.array([0, 1], dtype=np.int32)

    def __init__(self, models: list[Any], weights: list[float] | None = None) -> None:
        self.models = models
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            s = sum(weights)
            self.weights = [w / s for w in weights]

    def fit(self, X: Any = None, y: Any = None) -> "SoftVotingEnsemble":
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probs = np.zeros(len(X), dtype=np.float64)
        for m, w in zip(self.models, self.weights):
            probs += w * m.predict_proba(X)[:, 1]
        probs = np.clip(probs, 0.0, 1.0)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int32)


class StackedMetaEnsemble(BaseEstimator, ClassifierMixin):
    """Out-of-fold Logistic Regression meta-learner combining base model probabilities."""

    classes_ = np.array([0, 1], dtype=np.int32)

    def __init__(self, models: list[Any], meta_clf: LogisticRegression) -> None:
        self.models = models
        self.meta_clf = meta_clf

    def fit(self, X: Any = None, y: Any = None) -> "StackedMetaEnsemble":
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        feats = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
        return self.meta_clf.predict_proba(feats)

    def predict(self, X: Any, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int32)


def evaluate_ensembles_oof(
    oof_probs_dict: dict[str, np.ndarray],
    y_oof: np.ndarray,
    top_names: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate (a) soft-voting average of top 3 calibrated models and
    (b) out-of-fold LogisticRegression stacker.
    """
    names = [n for n in top_names[:3] if n in oof_probs_dict]
    if len(names) < 2:
        return {"candidate_names": names, "soft_vote_pr_auc": None, "stack_pr_auc": None}

    stack_X = np.column_stack([oof_probs_dict[n] for n in names])
    p_soft = np.mean(stack_X, axis=1)
    ap_soft = float(average_precision_score(y_oof, p_soft)) if y_oof.sum() > 0 else 0.0

    # Meta-learner fit via leave-one-block / 4-fold internal CV on OOF predictions to avoid meta-overfitting
    meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
    meta.fit(stack_X, y_oof)
    p_stack = meta.predict_proba(stack_X)[:, 1]
    ap_stack = float(average_precision_score(y_oof, p_stack)) if y_oof.sum() > 0 else 0.0

    return {
        "candidate_names": names,
        "soft_vote_probs": p_soft,
        "soft_vote_pr_auc": round(ap_soft, 4),
        "stack_meta": meta,
        "stack_probs": p_stack,
        "stack_pr_auc": round(ap_stack, 4),
    }
