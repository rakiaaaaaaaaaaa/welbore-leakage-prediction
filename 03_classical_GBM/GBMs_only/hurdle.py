"""Hurdle (two-part) regressor for zero-inflated severity targets.

Formalizes as a single trainable, sklearn-compatible estimator the same idea
guide.md's post-hoc "Plan B" used (`risk_score = P(leak) x severity`), but
applied one level down: within Q3 itself, since `inferred_flow_m3d` among
leaking wells is 21.9% exact zeros (a well can be flagged as leaking before
any flow was measured -- see step 2's target-consistency audit).

    stage 1: binary classifier,        P(y > 0 | X)
    stage 2: regressor on log1p(y),    fit only on rows where y > 0
    prediction:                        P(y > 0) * expm1(E[log1p(y) | y > 0])

Stage 2 is fit on log1p(y) (not raw y) because, conditional on being
positive, `inferred_flow_m3d` is still heavily right-skewed -- ordinary
squared-error regression on the raw positive values would be dominated by
the largest few wells.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.base import BaseEstimator, RegressorMixin, clone


class HurdleRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, classifier=None, regressor=None):
        self.classifier = classifier
        self.regressor = regressor

    def _default_classifier(self):
        return lgb.LGBMClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=42, verbosity=-1,
        )

    def _default_regressor(self):
        return lgb.LGBMRegressor(n_estimators=300, n_jobs=-1, random_state=42, verbosity=-1)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        is_positive = (y > 0).astype(int)

        self.classifier_ = clone(self.classifier) if self.classifier is not None else self._default_classifier()
        self.classifier_.fit(X, is_positive)

        pos_mask = is_positive == 1
        X_pos = X.iloc[pos_mask] if hasattr(X, "iloc") else X[pos_mask]
        self.regressor_ = clone(self.regressor) if self.regressor is not None else self._default_regressor()
        self.regressor_.fit(X_pos, np.log1p(y[pos_mask]))
        return self

    def predict(self, X):
        p_positive = self.classifier_.predict_proba(X)[:, 1]
        magnitude = np.expm1(self.regressor_.predict(X))
        magnitude = np.clip(magnitude, 0.0, None)
        return p_positive * magnitude
