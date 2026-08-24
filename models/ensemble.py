"""Ensemble builders: voting, stacking and weighted blending.

Voting and stacking refit their base learners (that is what makes them honest);
blending reuses the pipelines that were already fitted during earlier runs, which
makes it nearly instant and lets the UI show how much each base model
contributed to a prediction.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

ENSEMBLE_METHODS = {
    "voting": "Voting",
    "stacking": "Stacking",
    "blending": "Weighted blend",
}

META_LEARNERS = {
    "classification": {
        "logistic": ("Logistic Regression", lambda: LogisticRegression(max_iter=2000)),
        "rf": ("Random Forest", lambda: _rf(True)),
        "gb": ("Gradient Boosting", lambda: _gb(True)),
    },
    "regression": {
        "linear": ("Linear Regression", lambda: LinearRegression()),
        "ridge": ("Ridge", lambda: _ridge()),
        "rf": ("Random Forest", lambda: _rf(False)),
        "gb": ("Gradient Boosting", lambda: _gb(False)),
    },
}


def _rf(is_classifier: bool):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestClassifier if is_classifier else RandomForestRegressor
    return cls(n_estimators=200, random_state=42, n_jobs=-1)


def _gb(is_classifier: bool):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    cls = GradientBoostingClassifier if is_classifier else GradientBoostingRegressor
    return cls(random_state=42)


def _ridge():
    from sklearn.linear_model import Ridge

    return Ridge(alpha=1.0, random_state=42)


class EnsembleError(Exception):
    """Raised with a user-facing message when an ensemble cannot be assembled."""


# ------------------------------------------------------------------- blending
class BlendEnsemble(BaseEstimator):
    """Weighted average of *already fitted* estimators.

    Unlike ``VotingClassifier`` this never refits the bases, so building it from
    completed runs is instantaneous.  ``fit`` only records the class list.
    """

    def __init__(
        self,
        estimators: Sequence[tuple[str, Any]] | None = None,
        weights: Sequence[float] | None = None,
        task: str = "classification",
    ) -> None:
        self.estimators = list(estimators or [])
        self.weights = list(weights) if weights is not None else None
        self.task = task

    def _normalised_weights(self) -> np.ndarray:
        count = len(self.estimators)
        if not count:
            raise EnsembleError("A blend needs at least one base model.")
        raw = np.asarray(self.weights if self.weights else [1.0] * count, dtype=float)
        if len(raw) != count:
            raw = np.ones(count, dtype=float)
        total = raw.sum()
        return raw / total if total > 0 else np.ones(count) / count

    def fit(self, X, y=None):  # noqa: N803
        if self.task == "classification" and y is not None:
            self.classes_ = np.unique(y)
        elif self.task == "classification":
            first = self.estimators[0][1]
            self.classes_ = getattr(first, "classes_", np.array([0, 1]))
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):  # noqa: N803
        if self.task != "classification":
            raise AttributeError("predict_proba is only available for classification blends.")
        weights = self._normalised_weights()
        total: np.ndarray | None = None
        for weight, (_, estimator) in zip(weights, self.estimators):
            proba = _proba_of(estimator, X, getattr(self, "classes_", None))
            total = proba * weight if total is None else total + proba * weight
        assert total is not None
        return total

    def predict(self, X):  # noqa: N803
        if self.task == "classification":
            proba = self.predict_proba(X)
            classes = getattr(self, "classes_", np.arange(proba.shape[1]))
            return np.asarray(classes)[np.argmax(proba, axis=1)]

        weights = self._normalised_weights()
        stacked = np.column_stack([np.asarray(est.predict(X), dtype=float) for _, est in self.estimators])
        return stacked @ weights

    def contributions(self, X) -> dict[str, np.ndarray]:
        """Per-base-model prediction, for the ensemble decomposition view."""
        result: dict[str, np.ndarray] = {}
        for name, estimator in self.estimators:
            if self.task == "classification":
                proba = _proba_of(estimator, X, getattr(self, "classes_", None))
                result[name] = proba.max(axis=1)
            else:
                result[name] = np.asarray(estimator.predict(X), dtype=float)
        return result


def _proba_of(estimator: Any, X, classes: np.ndarray | None) -> np.ndarray:  # noqa: N803
    """Probability matrix from any estimator, aligned to ``classes``."""
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype=float)
    elif hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float)
        if scores.ndim == 1:
            positive = 1.0 / (1.0 + np.exp(-scores))
            proba = np.column_stack([1 - positive, positive])
        else:
            exp = np.exp(scores - scores.max(axis=1, keepdims=True))
            proba = exp / exp.sum(axis=1, keepdims=True)
    else:  # hard labels only - one-hot them
        predictions = np.asarray(estimator.predict(X))
        known = classes if classes is not None else np.unique(predictions)
        proba = np.zeros((len(predictions), len(known)), dtype=float)
        lookup = {label: index for index, label in enumerate(known)}
        for row, label in enumerate(predictions):
            if label in lookup:
                proba[row, lookup[label]] = 1.0
        return proba

    # Align an estimator that only knows a subset of the classes.
    estimator_classes = getattr(estimator, "classes_", None)
    if classes is not None and estimator_classes is not None and len(estimator_classes) != len(classes):
        aligned = np.zeros((proba.shape[0], len(classes)), dtype=float)
        lookup = {label: index for index, label in enumerate(classes)}
        for column, label in enumerate(estimator_classes):
            if label in lookup:
                aligned[:, lookup[label]] = proba[:, column]
        return aligned
    return proba


def optimise_blend_weights(
    estimators: Sequence[tuple[str, Any]],
    X_validation,  # noqa: N803
    y_validation,
    *,
    task: str,
    metric: str = "auto",
    n_samples: int = 300,
    seed: int = 42,
) -> tuple[list[float], float]:
    """Search Dirichlet-sampled weight vectors for the best validation score.

    Returns ``(weights, score)``; the score is always "higher is better".
    """
    from evaluation.metrics import score_predictions

    if not estimators:
        raise EnsembleError("A blend needs at least one base model.")
    if metric == "auto":
        metric = "f1" if task == "classification" else "r2"

    rng = np.random.default_rng(seed)
    count = len(estimators)

    candidates = [np.ones(count) / count]                      # equal weights
    candidates += list(np.eye(count))                          # each model alone
    candidates += list(rng.dirichlet(np.ones(count), size=max(0, n_samples)))

    best_weights, best_score = candidates[0], -np.inf
    for weights in candidates:
        blend = BlendEnsemble(estimators, weights=list(weights), task=task).fit(X_validation, y_validation)
        try:
            predictions = blend.predict(X_validation)
            score = score_predictions(y_validation, predictions, task=task, metric=metric)
        except Exception:
            continue
        if np.isfinite(score) and score > best_score:
            best_weights, best_score = weights, score

    return [round(float(w), 4) for w in best_weights], float(best_score)


# ----------------------------------------------------------- voting / stacking
def build_voting(
    estimators: Sequence[tuple[str, Any]],
    *,
    task: str,
    voting: str = "soft",
    weights: Sequence[float] | None = None,
) -> Any:
    """A voting ensemble that refits clones of the supplied pipelines."""
    if len(estimators) < 2:
        raise EnsembleError("Voting needs at least two base models.")
    cloned = [(name, clone(est)) for name, est in estimators]
    weight_list = list(weights) if weights else None

    if task == "classification":
        if voting == "soft":
            unsupported = [
                name for name, est in estimators if not _supports_proba(est)
            ]
            if unsupported:
                raise EnsembleError(
                    "Soft voting needs probabilities, which these models do not provide: "
                    + ", ".join(unsupported)
                    + ".\nSwitch to hard voting or drop them from the ensemble."
                )
        return VotingClassifier(estimators=cloned, voting=voting, weights=weight_list, n_jobs=1)
    return VotingRegressor(estimators=cloned, weights=weight_list, n_jobs=1)


def build_stacking(
    estimators: Sequence[tuple[str, Any]],
    *,
    task: str,
    meta_learner: str = "auto",
    cv_folds: int = 5,
    passthrough: bool = False,
    random_state: int = 42,
) -> Any:
    """A stacking ensemble: base learners feed out-of-fold predictions to a meta model."""
    if len(estimators) < 2:
        raise EnsembleError("Stacking needs at least two base models.")
    cloned = [(name, clone(est)) for name, est in estimators]

    catalogue = META_LEARNERS["classification" if task == "classification" else "regression"]
    if meta_learner == "auto" or meta_learner not in catalogue:
        meta_learner = "logistic" if task == "classification" else "ridge"
    final_estimator = catalogue[meta_learner][1]()

    folds = max(2, int(cv_folds))
    if task == "classification":
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        return StackingClassifier(
            estimators=cloned, final_estimator=final_estimator, cv=cv,
            passthrough=passthrough, n_jobs=1,
        )
    cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    return StackingRegressor(
        estimators=cloned, final_estimator=final_estimator, cv=cv,
        passthrough=passthrough, n_jobs=1,
    )


def _supports_proba(estimator: Any) -> bool:
    target = estimator
    if hasattr(estimator, "named_steps"):          # unwrap a Pipeline
        target = list(estimator.named_steps.values())[-1]
    return hasattr(target, "predict_proba")


def describe_ensemble(method: str, members: Sequence[str], options: dict[str, Any]) -> str:
    """One-line summary shown on the ensemble card."""
    names = ", ".join(members)
    if method == "voting":
        kind = options.get("voting", "soft")
        weights = options.get("weights")
        suffix = f", weights {weights}" if weights else ""
        return f"{kind.capitalize()} voting over {len(members)} models ({names}){suffix}"
    if method == "stacking":
        meta = options.get("meta_learner", "auto")
        return f"Stacking {len(members)} models ({names}) -> {meta} meta-learner, {options.get('cv_folds', 5)}-fold"
    weights = options.get("weights") or []
    pairs = ", ".join(f"{n} {w:.2f}" for n, w in zip(members, weights)) if weights else names
    return f"Weighted blend of {len(members)} models ({pairs})"
