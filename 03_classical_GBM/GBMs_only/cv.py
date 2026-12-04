"""Grouped cross-validation harness, with Optuna-driven hyperparameter tuning.

**Deviation from the original pipeline's nested CV, and why:** the original
120,001-row subsample used *nested* CV -- a fresh hyperparameter search inside
every one of the 5 outer folds. At this project's full 510,397-row scale that
would multiply to hours per tuned model. Instead, hyperparameters are tuned
**once** (a single Optuna study with grouped inner CV over the whole modeling
dataset), then that one fixed hyperparameter set is reused for all 5 outer
OOF folds and the final full-data model.

This means hyperparameter *selection* has mild optimistic bias -- it saw
every group before outer-fold scoring happens, rather than only each fold's
training groups. It does NOT mean any model's *weights* are fit on data
outside its own training fold: every OOF fold still trains only on its
outer-train rows and predicts on its own held-out rows, which is where the
large majority of leakage risk actually lives. This is a standard, explicit
tractability trade-off, not a silent shortcut.

**Optuna vs. the original RandomizedSearchCV:** TPE-sampled trials focus the
search on promising regions instead of sampling blind, and a median pruner
drops a trial partway through its inner folds once it's clearly worse than
the trials seen so far -- both make better use of the same trial budget.
During the *tuning* objective only (not the final outer-fold/full-data fits),
gradient-boosting builders (LightGBM/XGBoost/CatBoost) are fit with native
early stopping against each inner fold's held-out slice, so a trial's
`n_estimators`-type parameter acts as an upper cap rather than a value that
must be fit exactly -- avoiding wasted trees on trials that would obviously
overfit well before the cap. HistGradientBoosting already runs its own
automatic early stopping internally and needs no special handling. Once
tuning picks a final parameter set (including whatever n_estimators/
iterations value won), the outer OOF folds and the final full-data model fit
with that fixed value directly, no further early stopping -- avoiding
per-fold-dependent model complexity in the reported result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import average_precision_score, r2_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)

EARLY_STOPPING_ROUNDS = 50


def _suggest_params(trial: "optuna.Trial", param_spec: dict) -> dict:
    params = {}
    for name, spec in param_spec.items():
        kind = spec[0]
        if kind == "int":
            log = len(spec) > 3 and spec[3] == "log"
            params[name] = trial.suggest_int(name, spec[1], spec[2], log=log)
        elif kind == "float":
            log = len(spec) > 3 and spec[3] == "log"
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=log)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec[1])
        else:
            raise ValueError(f"unknown param spec kind: {kind!r}")
    return params


def _fit_for_tuning(model, X_tr, y_tr, X_val, y_val):
    """Fit with native early stopping for the three GBM libraries; plain
    .fit() for everything else (HistGradientBoosting manages its own
    internal early stopping already and needs no special-casing)."""
    if isinstance(model, lgb.LGBMModel):
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    elif isinstance(model, xgb.XGBModel):
        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    elif isinstance(model, cb.CatBoost):
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val),
                  early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)
    else:
        model.fit(X_tr, y_tr)
    return model


def tune_hyperparameters(builder, param_spec: dict, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                          task_type: str, n_trials: int = config.N_TUNING_ITER, inner_folds: int = 3,
                          search_n_jobs: int = 1):
    n_groups = groups.nunique()
    cv = GroupKFold(n_splits=min(inner_folds, max(n_groups, 2)))
    folds = list(cv.split(X, y, groups))
    scorer = average_precision_score if task_type == "classification" else r2_score

    def objective(trial: "optuna.Trial") -> float:
        params = _suggest_params(trial, param_spec)
        fold_scores = []
        for step, (train_idx, val_idx) in enumerate(folds):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
            model = builder(y_tr)
            model.set_params(**params)
            _fit_for_tuning(model, X_tr, y_tr, X_val, y_val)

            pred = model.predict_proba(X_val)[:, 1] if task_type == "classification" else model.predict(X_val)
            fold_scores.append(scorer(y_val, pred))

            trial.report(float(np.mean(fold_scores)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=search_n_jobs, show_progress_bar=False)
    return study.best_params


def grouped_cv_oof(builder, best_params: dict | None, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                    task_type: str, n_folds: int = config.N_FOLDS) -> np.ndarray:
    """Fixed-hyperparameter grouped outer CV producing honest OOF predictions
    -- each fold's model is fit only on that fold's training rows."""
    n_groups = groups.nunique()
    outer = GroupKFold(n_splits=min(n_folds, max(n_groups, 2)))
    oof = np.full(len(y), np.nan)

    for train_idx, test_idx in outer.split(X, y, groups):
        model = builder(y.iloc[train_idx])
        if best_params:
            model.set_params(**best_params)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        if task_type == "classification":
            oof[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
        else:
            oof[test_idx] = model.predict(X.iloc[test_idx])
    return oof


def fit_final_model(builder, best_params: dict | None, X: pd.DataFrame, y: pd.Series):
    model = builder(y)
    if best_params:
        model.set_params(**best_params)
    model.fit(X, y)
    return model


def run_task_models(X: pd.DataFrame, y: pd.Series, groups: pd.Series, task_type: str,
                     registry: dict, verbose: bool = True,
                     n_iter: int = config.N_TUNING_ITER, inner_folds: int = 3,
                     n_folds: int = config.N_FOLDS, gpu_model_names: frozenset = frozenset()) -> dict:
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    groups = pd.Series(np.asarray(groups)).reset_index(drop=True)

    results = {}
    for name, (builder, param_spec, tuned) in registry.items():
        if verbose:
            print(f"    [{task_type}] {name} ...", flush=True)

        best_params = None
        if tuned and param_spec:
            search_n_jobs = 1 if name in gpu_model_names else -1
            if verbose:
                print(f"        tuning (Optuna, {n_iter} trials x {inner_folds} inner folds, "
                      f"search_n_jobs={search_n_jobs}) ...", flush=True)
            best_params = tune_hyperparameters(builder, param_spec, X, y, groups, task_type,
                                                n_iter, inner_folds, search_n_jobs=search_n_jobs)

        oof = grouped_cv_oof(builder, best_params, X, y, groups, task_type, n_folds)
        final_model = fit_final_model(builder, best_params, X, y)

        results[name] = {
            "oof_predictions": oof,
            "best_params": best_params,
            "final_model": final_model,
            "tuned": tuned,
        }
    return results
