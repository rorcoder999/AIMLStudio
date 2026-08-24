"""Compatibility wrappers around third-party estimators."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder


class LabelEncodedClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a classifier that insists on integer targets in ``0..n_classes-1``.

    XGBoost raises ``Invalid classes inferred from unique values of y`` when the
    target holds strings, which is exactly what a CSV usually contains.  This
    wrapper encodes on ``fit`` and decodes on ``predict``, so string labels work
    everywhere and ``classes_`` still reports the original values.
    """

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X, y, **fit_params):  # noqa: N803
        self.encoder_ = LabelEncoder()
        encoded = self.encoder_.fit_transform(np.asarray(y).ravel())
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, encoded, **fit_params)
        return self

    def predict(self, X):  # noqa: N803
        predictions = np.asarray(self.estimator_.predict(X))
        # Some backends return probabilities-as-floats; round before decoding.
        if predictions.dtype.kind == "f":
            predictions = np.rint(predictions).astype(int)
        return self.encoder_.inverse_transform(np.clip(predictions, 0, len(self.classes_) - 1))

    def predict_proba(self, X):  # noqa: N803
        return self.estimator_.predict_proba(X)

    def decision_function(self, X):  # noqa: N803
        return self.estimator_.decision_function(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_

    @property
    def coef_(self):
        return self.estimator_.coef_

    def __sklearn_tags__(self):
        # Delegate capability tags so Pipeline/CV treat this like the inner model.
        return self.estimator.__sklearn_tags__()
