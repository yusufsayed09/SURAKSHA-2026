from __future__ import annotations

import os
from typing import Any, Callable

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MPLCONFIGDIR", str(__import__("pathlib").Path(__file__).resolve().parent.parent / "reports" / "_mpl_cache"))

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    scale_numeric: bool = False,
    onehot_cat: bool = False,
) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    transformers: list[tuple[str, Any, list[str]]] = [("num", num_pipe, numeric_cols)]
    if categorical_cols:
        if onehot_cat:
            cat_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
        else:
            cat_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ]
            )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_clf(
    model_family: str,
    params: dict[str, Any],
    n_cat_cols: int,
    *,
    pos_weight: float,
    monotone_vector: list[int] | None = None,
    use_smote: bool = False,
    n_train_rows: int | None = None,
    seed: int = 42,
) -> Any:
    sub_frac = min(0.75, 12000.0 / n_train_rows) if (n_train_rows and n_train_rows > 15000) else 0.75
    if model_family == "logistic_regression":
        return LogisticRegression(
            C=float(params.get("C", 0.5)),
            max_iter=1500,
            class_weight=None if use_smote else "balanced",
            random_state=seed,
        )
    if model_family == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 160)),
            max_depth=int(params.get("max_depth", 8)),
            min_samples_leaf=int(params.get("min_samples_leaf", 4)),
            max_features=params.get("max_features", "sqrt"),
            max_samples=sub_frac,
            class_weight=None if use_smote else "balanced_subsample",
            random_state=seed,
            n_jobs=4,
        )
    if model_family == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(params.get("n_estimators", 160)),
            max_depth=int(params.get("max_depth", 9)),
            min_samples_leaf=int(params.get("min_samples_leaf", 4)),
            max_features=params.get("max_features", "sqrt"),
            bootstrap=True,
            max_samples=sub_frac,
            class_weight=None if use_smote else "balanced_subsample",
            random_state=seed,
            n_jobs=4,
        )
    if model_family == "lightgbm":
        lgb_kwargs: dict[str, Any] = {
            "n_estimators": int(params.get("n_estimators", 300)),
            "learning_rate": float(params.get("learning_rate", 0.04)),
            "num_leaves": int(params.get("num_leaves", 23)),
            "max_depth": int(params.get("max_depth", 6)),
            "min_child_samples": int(params.get("min_child_samples", 15)),
            "subsample": float(params.get("subsample", 0.85)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.85)),
            "reg_alpha": float(params.get("reg_alpha", 0.1)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "scale_pos_weight": 1.0 if use_smote else float(params.get("spw_scale", 1.0)) * pos_weight,
            "random_state": seed,
            "n_jobs": 4,
            "verbose": -1,
        }
        if monotone_vector is not None and params.get("use_monotone", False):
            full_mono = list(monotone_vector) + [0] * n_cat_cols
            lgb_kwargs["monotone_constraints"] = full_mono
        return LGBMClassifier(**lgb_kwargs)
    if model_family == "xgboost":
        xgb_kwargs: dict[str, Any] = {
            "n_estimators": int(params.get("n_estimators", 300)),
            "learning_rate": float(params.get("learning_rate", 0.04)),
            "max_depth": int(params.get("max_depth", 5)),
            "min_child_weight": float(params.get("min_child_weight", 3.0)),
            "subsample": float(params.get("subsample", 0.85)),
            "colsample_bytree": float(params.get("colsample_bytree", 0.85)),
            "reg_alpha": float(params.get("reg_alpha", 0.1)),
            "reg_lambda": float(params.get("reg_lambda", 1.0)),
            "scale_pos_weight": 1.0 if use_smote else float(params.get("spw_scale", 1.0)) * pos_weight,
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_bin": 128,
            "random_state": seed,
            "n_jobs": 4,
        }
        if monotone_vector is not None and params.get("use_monotone", False):
            full_mono = list(monotone_vector) + [0] * n_cat_cols
            xgb_kwargs["monotone_constraints"] = "(" + ",".join(str(v) for v in full_mono) + ")"
        return XGBClassifier(**xgb_kwargs)
    if model_family == "catboost":
        return CatBoostClassifier(
            iterations=int(params.get("iterations", 200)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            depth=int(params.get("depth", 5)),
            l2_leaf_reg=float(params.get("l2_leaf_reg", 3.0)),
            rsm=0.8,
            border_count=64,
            auto_class_weights=None if use_smote else "Balanced",
            random_seed=seed,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown model_family: {model_family}")


def build_candidate_pipeline(
    model_family: str,
    params: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    pos_weight: float,
    monotone_vector: list[int] | None = None,
    use_smote: bool = False,
    n_train_rows: int | None = None,
    seed: int = 42,
) -> Any:
    scale_num = model_family == "logistic_regression"
    ohe_cat = model_family in ("logistic_regression", "random_forest", "extra_trees")
    pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale_num, onehot_cat=ohe_cat)
    clf = _build_clf(
        model_family,
        params,
        len(categorical_cols),
        pos_weight=pos_weight,
        monotone_vector=monotone_vector,
        use_smote=use_smote,
        n_train_rows=n_train_rows,
        seed=seed,
    )
    if use_smote:
        return ImbPipeline(
            [
                ("pre", pre),
                ("smote", SMOTE(sampling_strategy=0.25, random_state=seed)),
                ("clf", clf),
            ]
        )
    return Pipeline([("pre", pre), ("clf", clf)])


def _suggest_params(trial: optuna.Trial, family: str, *, allow_monotone: bool) -> dict[str, Any]:
    if family == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if family in ("random_forest", "extra_trees"):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220, step=20),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if family == "lightgbm":
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "spw_scale": trial.suggest_float("spw_scale", 0.5, 1.5),
            "use_monotone": trial.suggest_categorical("use_monotone", [False, True]) if allow_monotone else False,
        }
        return p
    if family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "spw_scale": trial.suggest_float("spw_scale", 0.5, 1.5),
            "use_monotone": trial.suggest_categorical("use_monotone", [False, True]) if allow_monotone else False,
        }
    if family == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 220, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "depth": trial.suggest_int("depth", 4, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
        }
    raise ValueError(family)


def tune_model_optuna(
    *,
    task_name: str,
    model_family: str,
    folds: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, np.ndarray | None]],
    numeric_cols: list[str],
    categorical_cols: list[str],
    monotone_vector: list[int] | None,
    n_trials: int = 50,
    allow_smote: bool = False,
    seed: int = 42,
    mlruns_uri: str | None = None,
) -> dict[str, Any]:
    """
    Tune one model family across pre-built honest CV folds using Optuna TPE + MedianPruner.
    Objective: Mean validation PR-AUC across folds. Logs trials to local MLflow file store.
    """
    if mlruns_uri:
        mlflow.set_tracking_uri(mlruns_uri)
        mlflow.set_experiment(f"suraksha_{task_name}")

    scale_num = model_family == "logistic_regression"
    ohe_cat = model_family in ("logistic_regression", "random_forest", "extra_trees")

    # Pre-transform folds once per model family (preprocessor has no Optuna hyperparameters)
    cached_folds: list[dict[str, Any]] = []
    for f_idx, (X_tr, y_tr, X_va, y_va, w_tr) in enumerate(folds):
        fold_pre = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale_num, onehot_cat=ohe_cat)
        X_tr_t = np.asarray(fold_pre.fit_transform(X_tr), dtype=np.float32)
        X_va_t = np.asarray(fold_pre.transform(X_va), dtype=np.float32)
        y_tr_np = np.asarray(y_tr, dtype=np.int32)
        y_va_np = np.asarray(y_va, dtype=np.int32)
        n_pos = max(1, int(y_tr_np.sum()))
        n_neg = max(1, int(len(y_tr_np) - n_pos))
        pos_weight = n_neg / float(n_pos)
        X_tr_sm, y_tr_sm = (None, None)
        if allow_smote and n_pos >= 12:
            X_tr_sm, y_tr_sm = SMOTE(sampling_strategy=0.25, random_state=seed + f_idx).fit_resample(X_tr_t, y_tr_np)
            X_tr_sm = np.asarray(X_tr_sm, dtype=np.float32)
        cached_folds.append(
            {
                "X_tr": X_tr_t,
                "y_tr": y_tr_np,
                "X_tr_sm": X_tr_sm,
                "y_tr_sm": y_tr_sm,
                "X_va": X_va_t,
                "y_va": y_va_np,
                "w_tr": w_tr,
                "pos_weight": pos_weight,
            }
        )

    n_cat_cols = len(categorical_cols)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_family, allow_monotone=monotone_vector is not None)
        use_smote = bool(trial.suggest_categorical("use_smote", [False, True])) if allow_smote else False

        fold_scores: list[float] = []
        for f_idx, fc in enumerate(cached_folds):
            apply_smote = use_smote and (fc["X_tr_sm"] is not None)
            X_fit = fc["X_tr_sm"] if apply_smote else fc["X_tr"]
            y_fit = fc["y_tr_sm"] if apply_smote else fc["y_tr"]
            clf = _build_clf(
                model_family,
                params,
                n_cat_cols,
                pos_weight=fc["pos_weight"],
                monotone_vector=monotone_vector,
                use_smote=apply_smote,
                n_train_rows=len(y_fit),
                seed=seed + f_idx,
            )
            fit_kw: dict[str, Any] = {}
            if fc["w_tr"] is not None and not apply_smote and model_family != "catboost":
                fit_kw["sample_weight"] = fc["w_tr"]
            clf.fit(X_fit, y_fit, **fit_kw)
            p_va = clf.predict_proba(fc["X_va"])[:, 1]
            ap = float(average_precision_score(fc["y_va"], p_va)) if fc["y_va"].sum() > 0 else 0.0
            fold_scores.append(ap)
            trial.report(float(np.mean(fold_scores)), step=f_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    actual_trials = 15 if model_family == "logistic_regression" else n_trials

    def _progress_cb(st: optuna.Study, tr: optuna.trial.FrozenTrial) -> None:
        if (tr.number + 1) % 10 == 0 or (tr.number + 1) == actual_trials:
            try:
                bv = st.best_value
            except Exception:
                bv = float("nan")
            print(f"    [{task_name}/{model_family}] trial {tr.number + 1}/{actual_trials} (best_cv_pr={bv:.4f})", flush=True)

    with joblib.parallel_backend("threading", n_jobs=4):
        study.optimize(objective, n_trials=actual_trials, callbacks=[_progress_cb], show_progress_bar=False)

    best_params = dict(study.best_params)
    best_smote = bool(best_params.pop("use_smote", False))
    best_val_pr = float(study.best_value)
    print(f"  [Optuna] {task_name} / {model_family}: CV PR-AUC={best_val_pr:.4f} ({len(study.trials)} trials)", flush=True)

    if mlruns_uri:
        with mlflow.start_run(run_name=f"{task_name}_{model_family}"):
            mlflow.log_params({"model_family": model_family, "use_smote": best_smote, **best_params})
            mlflow.log_metric("cv_mean_pr_auc", best_val_pr)

    return {
        "model_family": model_family,
        "best_params": best_params,
        "use_smote": best_smote,
        "cv_mean_pr_auc": round(best_val_pr, 4),
        "n_trials": len(study.trials),
    }
