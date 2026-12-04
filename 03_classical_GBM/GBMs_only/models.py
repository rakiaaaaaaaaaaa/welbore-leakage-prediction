"""Classical model registries for Q1 (classification), Q2/Q3 (regression),
and Q3's zero-inflated-severity specialists.

Selected from proposition.txt section 3's full list ("Logistic Regression,
Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, SVM, Naive Bayes,
KNN") by fitness for THIS data, not by mechanically implementing everything
named. At 510,397 rows x 139 features with a 7.2%-positive imbalanced target:

  - Kept: Logistic Regression (linear baseline), Decision Tree (interpretable
    baseline), Random Forest, HistGradientBoosting, XGBoost, LightGBM,
    CatBoost. Together these span linear / single-tree / bagged / three
    different boosted-tree implementations -- a meaningful comparison.
  - Dropped SVM (kernel SVC is O(n^2)-O(n^3) training cost; at this row
    count a single fit would take hours-to-days. A linear SVM would just
    duplicate what Logistic Regression already covers on this data).
  - Dropped Naive Bayes (assumes conditionally independent features; badly
    violated here even after VIF pruning -- e.g. the five casing strings'
    depth/diameter/cement features are still structurally correlated by
    well design -- so it reliably underperforms every other model here).
  - Dropped KNN (curse of dimensionality at 139 features, plus O(n) query
    cost per prediction x 5-fold CV x 400k+ rows makes it both slow and
    not competitive with tree ensembles on tabular data like this).

Param search spaces are declarative tuples, not library-specific distribution
objects, so `cv.py`'s Optuna tuner can translate them generically:
  ("int", low, high[, "log"])
  ("float", low, high[, "log"])
  ("categorical", [choices])

GPU usage (benchmarked directly on this machine -- NVIDIA RTX 4050 Laptop,
6GB VRAM, CUDA 12.4): XGBoost `device="cuda"` and CatBoost `task_type="GPU"`
both give a genuine ~2-2.5x speedup here and are used by default. LightGBM's
pip-wheel GPU backend is OpenCL-based and on this machine picks the
*integrated* Intel GPU rather than the NVIDIA card -- it benchmarked slower
than CPU, so LightGBM stays on CPU (`n_jobs=-1`).

Q3 (`inferred_flow_m3d`, leaking wells) is 21.9% exact zeros with skew ~18 --
a zero-inflated semicontinuous distribution, not just "heavily skewed". The
original study's plain log1p + squared-error regressors all failed the
MSE < Var(Y) gate. Two specialist families, standard for exactly this data
shape (insurance-claims-severity literature), are added alongside (not
instead of) that family:
  - Tweedie-loss LightGBM/XGBoost/CatBoost, fit on the RAW target (Tweedie's
    loss already models the zero-inflated right skew directly; log1p'ing
    first would fight the loss function, not help it).
  - A hurdle (two-part) model: P(flow > 0) x E[flow | flow > 0] -- formalizes
    as one trainable estimator the same idea guide.md's post-hoc Plan B used.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                               RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402
from hurdle import HurdleRegressor  # noqa: E402


# ---------------------------------------------------------------------------
# Classification registry (Q1: leakage_exists)
# ---------------------------------------------------------------------------
def _classifier_registry():
    def logreg_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.RANDOM_STATE)),
        ])

    def tree_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(class_weight="balanced", max_depth=10, random_state=config.RANDOM_STATE)),
        ])

    def rf_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_STATE
            )),
        ])

    def histgb_builder(y_train=None):
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=config.RANDOM_STATE)

    def xgb_builder(y_train=None):
        spw = 1.0
        if y_train is not None:
            n_pos = max(int(np.sum(y_train == 1)), 1)
            n_neg = max(int(np.sum(y_train == 0)), 1)
            spw = n_neg / n_pos
        return xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="aucpr", scale_pos_weight=spw,
            n_jobs=1, random_state=config.RANDOM_STATE, tree_method="hist", device="cuda",
        )

    def lgbm_builder(y_train=None):
        # n_jobs=1: Optuna trials run sequentially over folds already;
        # letting each fit also claim all cores would oversubscribe.
        return lgb.LGBMClassifier(
            class_weight="balanced", n_jobs=1, random_state=config.RANDOM_STATE, verbosity=-1
        )

    def catboost_builder(y_train=None):
        return cb.CatBoostClassifier(
            auto_class_weights="Balanced", random_state=config.RANDOM_STATE,
            verbose=False, task_type="GPU", devices="0",
        )

    histgb_spec = {
        "max_iter": ("int", 100, 400), "max_depth": ("categorical", [None, 3, 5, 7, 10]),
        "learning_rate": ("float", 0.01, 0.3, "log"), "l2_regularization": ("categorical", [0.0, 0.1, 1.0]),
        "max_leaf_nodes": ("categorical", [15, 31, 63, 127]),
    }
    xgb_spec = {
        "n_estimators": ("int", 100, 500), "max_depth": ("int", 3, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_weight": ("categorical", [1, 3, 5]),
    }
    lgbm_spec = {
        "n_estimators": ("int", 100, 500), "num_leaves": ("categorical", [15, 31, 63, 127]),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_samples": ("categorical", [5, 20, 50]),
    }
    catboost_spec = {
        "iterations": ("int", 200, 600), "depth": ("int", 4, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "l2_leaf_reg": ("float", 1, 10, "log"),
    }

    return {
        "Baseline (prior)": (lambda y_train=None: DummyClassifier(strategy="prior"), None, False),
        "Logistic Regression": (logreg_builder, None, False),
        "Decision Tree": (tree_builder, None, False),
        "Random Forest": (rf_builder, None, False),
        "HistGradientBoosting": (histgb_builder, histgb_spec, True),
        "XGBoost": (xgb_builder, xgb_spec, True),
        "LightGBM": (lgbm_builder, lgbm_spec, True),
        "CatBoost": (catboost_builder, catboost_spec, True),
    }


# ---------------------------------------------------------------------------
# Regression registry (Q2: time_to_leak_days, and Q3's log1p+squared-error family)
# ---------------------------------------------------------------------------
def _regressor_registry():
    def ridge_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=config.RANDOM_STATE)),
        ])

    def tree_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("reg", DecisionTreeRegressor(max_depth=10, random_state=config.RANDOM_STATE)),
        ])

    def rf_builder(y_train=None):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=config.RANDOM_STATE)),
        ])

    def histgb_builder(y_train=None):
        return HistGradientBoostingRegressor(random_state=config.RANDOM_STATE)

    def xgb_builder(y_train=None):
        return xgb.XGBRegressor(
            objective="reg:squarederror", n_jobs=1, random_state=config.RANDOM_STATE,
            tree_method="hist", device="cuda",
        )

    def lgbm_builder(y_train=None):
        return lgb.LGBMRegressor(n_jobs=1, random_state=config.RANDOM_STATE, verbosity=-1)

    def catboost_builder(y_train=None):
        return cb.CatBoostRegressor(
            random_state=config.RANDOM_STATE, verbose=False, task_type="GPU", devices="0",
        )

    histgb_spec = {
        "max_iter": ("int", 100, 400), "max_depth": ("categorical", [None, 3, 5, 7, 10]),
        "learning_rate": ("float", 0.01, 0.3, "log"), "l2_regularization": ("categorical", [0.0, 0.1, 1.0]),
        "max_leaf_nodes": ("categorical", [15, 31, 63, 127]),
    }
    xgb_spec = {
        "n_estimators": ("int", 100, 500), "max_depth": ("int", 3, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_weight": ("categorical", [1, 3, 5]),
    }
    lgbm_spec = {
        "n_estimators": ("int", 100, 500), "num_leaves": ("categorical", [15, 31, 63, 127]),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_samples": ("categorical", [5, 20, 50]),
    }
    catboost_spec = {
        "iterations": ("int", 200, 600), "depth": ("int", 4, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "l2_leaf_reg": ("float", 1, 10, "log"),
    }

    return {
        "Baseline (mean)": (lambda y_train=None: DummyRegressor(strategy="mean"), None, False),
        "Ridge": (ridge_builder, None, False),
        "Decision Tree": (tree_builder, None, False),
        "Random Forest": (rf_builder, None, False),
        "HistGradientBoosting": (histgb_builder, histgb_spec, True),
        "XGBoost": (xgb_builder, xgb_spec, True),
        "LightGBM": (lgbm_builder, lgbm_spec, True),
        "CatBoost": (catboost_builder, catboost_spec, True),
    }


# ---------------------------------------------------------------------------
# Zero-inflated-severity registry (Q3 only): Tweedie-loss boosters + hurdle.
# Trained on the RAW (non-log1p) target -- Tweedie's loss models the
# zero-inflated right skew directly.
# ---------------------------------------------------------------------------
def _severity_registry():
    def lgbm_tweedie_builder(y_train=None):
        return lgb.LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.3,
            n_jobs=1, random_state=config.RANDOM_STATE, verbosity=-1,
        )

    def xgb_tweedie_builder(y_train=None):
        return xgb.XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.3,
            n_jobs=1, random_state=config.RANDOM_STATE, tree_method="hist", device="cuda",
        )

    def catboost_tweedie_builder(y_train=None):
        return cb.CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.3",
            random_state=config.RANDOM_STATE, verbose=False, task_type="GPU", devices="0",
        )

    def hurdle_builder(y_train=None):
        return HurdleRegressor()

    tweedie_extra = {"tweedie_variance_power": ("float", 1.05, 1.95)}
    lgbm_spec = {
        "n_estimators": ("int", 100, 500), "num_leaves": ("categorical", [15, 31, 63, 127]),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_samples": ("categorical", [5, 20, 50]),
        **tweedie_extra,
    }
    xgb_spec = {
        "n_estimators": ("int", 100, 500), "max_depth": ("int", 3, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "subsample": ("categorical", [0.6, 0.8, 1.0]),
        "colsample_bytree": ("categorical", [0.6, 0.8, 1.0]), "min_child_weight": ("categorical", [1, 3, 5]),
        **tweedie_extra,
    }
    catboost_spec = {
        "iterations": ("int", 200, 600), "depth": ("int", 4, 9),
        "learning_rate": ("float", 0.01, 0.3, "log"), "l2_leaf_reg": ("float", 1, 10, "log"),
    }

    return {
        "LightGBM-Tweedie": (lgbm_tweedie_builder, lgbm_spec, True),
        "XGBoost-Tweedie": (xgb_tweedie_builder, xgb_spec, True),
        "CatBoost-Tweedie": (catboost_tweedie_builder, catboost_spec, True),
        "Hurdle (LightGBM+LightGBM)": (hurdle_builder, None, False),
    }


def get_registry(task_type: str) -> dict:
    if task_type == "classification":
        return _classifier_registry()
    if task_type == "severity":
        return _severity_registry()
    return _regressor_registry()


# Models whose builder puts work on the single 6GB GPU. Optuna trials for
# these run with search-level n_jobs=1 (trials evaluated sequentially, each
# one itself GPU-accelerated) -- concurrent joblib/optuna workers would open
# competing CUDA contexts on the same device otherwise.
GPU_MODEL_NAMES = {"XGBoost", "CatBoost", "XGBoost-Tweedie", "CatBoost-Tweedie"}
