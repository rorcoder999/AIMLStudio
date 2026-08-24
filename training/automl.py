"""Automated model selection.

Two levels of automation:

* :func:`recommend_pipeline` -- an instant, heuristic recommendation derived from
  the shape and health of the data, with no training at all.
* :class:`AutoMLJob` -- trains a short-list of models (optionally with a small
  random search each) and returns a ranked leaderboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dataio.profiler import DataProfile
from models import registry
from training.trainer import BatchTrainingJob, TrainingRequest
from utils.state import AppState, TrainedRun


@dataclass
class Recommendation:
    rank: int
    model_key: str
    model_label: str
    preprocessing: dict[str, Any]
    rationale: list[str]
    estimated_score: float
    estimated_seconds: float
    params: dict[str, Any] = field(default_factory=dict)


def recommend_pipeline(
    profile: DataProfile, task: str, *, top_k: int = 3
) -> list[Recommendation]:
    """Rank candidate pipelines using data characteristics only (no training)."""
    n_rows, n_features = profile.n_rows, profile.n_cols
    candidates = [m for m in registry.models_for_task(task) if m.available and m.family != "Deep Learning"]
    if not candidates:
        return []

    missing_fraction = profile.total_missing / max(n_rows * max(n_features, 1), 1)
    has_categorical = profile.type_counts.get("categorical", 0) > 0
    has_text = profile.type_counts.get("text", 0) > 0
    wide = n_features > max(50, n_rows / 10)

    scored: list[tuple[float, registry.ModelSpec, list[str]]] = []
    for spec in candidates:
        score, reasons = 0.0, []

        if spec.family == "Boosting":
            score += 3.0
            reasons.append("gradient boosting is the strongest default on tabular data")
        elif spec.family == "Ensemble":
            score += 2.4
            reasons.append("tree ensembles need little tuning and rarely underperform")
        elif spec.family == "Linear":
            score += 1.6
            reasons.append("linear models are fast and interpretable")
        elif spec.family == "Probabilistic":
            score += 1.2
        elif spec.family == "Instance-based":
            score += 0.8

        if n_rows < 300:
            if spec.family in {"Linear", "Probabilistic", "Instance-based"}:
                score += 1.8
                reasons.append(f"only {n_rows:,} rows, so a low-variance model is safer")
            if spec.family in {"Boosting", "Ensemble"}:
                score -= 0.6
        elif n_rows > 100_000:
            if spec.speed == "fast":
                score += 1.5
                reasons.append(f"{n_rows:,} rows, so training speed matters")
            elif spec.speed == "slow":
                score -= 2.5
                reasons.append("too slow at this data size")

        if wide and spec.family in {"Boosting", "Linear"}:
            score += 1.0
            reasons.append(f"{n_features} features suit a regularised model")
        if wide and spec.family == "Instance-based":
            score -= 1.5
            reasons.append("distance metrics degrade in high dimensions")

        if has_categorical and spec.handles_categorical:
            score += 1.0
            reasons.append("handles categorical features natively")
        if has_text and spec.key in {"multinomial_nb", "logistic_regression"}:
            score += 1.5
            reasons.append("a classic pairing with TF-IDF features")
        if profile.is_imbalanced and spec.key in {
            "lightgbm_classifier", "xgboost_classifier", "random_forest_classifier", "logistic_regression"
        }:
            score += 0.8
            reasons.append("supports class weighting for the imbalanced target")
        if missing_fraction > 0.05 and spec.family == "Boosting":
            score += 0.6
            reasons.append("tolerant of the remaining missing values")

        scored.append((score, spec, reasons))

    scored.sort(key=lambda item: item[0], reverse=True)

    recommendations: list[Recommendation] = []
    for position, (score, spec, reasons) in enumerate(scored[:top_k], start=1):
        recommendations.append(
            Recommendation(
                rank=position,
                model_key=spec.key,
                model_label=spec.label,
                preprocessing=_suggest_preprocessing(profile, spec, task),
                rationale=reasons[:4] or ["a solid general-purpose default"],
                estimated_score=_estimate_score(score, profile, task),
                estimated_seconds=_estimate_time(spec, n_rows, n_features),
                params=spec.defaults(),
            )
        )
    return recommendations


def _suggest_preprocessing(profile: DataProfile, spec: registry.ModelSpec, task: str) -> dict[str, Any]:
    """The preprocessing settings that pair best with a given model."""
    tree_like = spec.family in {"Boosting", "Ensemble", "Tree"}
    high_cardinality = any(
        c.inferred == "categorical" and c.unique > 20 for c in profile.columns
    )

    config: dict[str, Any] = {
        "numeric_impute": "median",
        "scaler": "none" if tree_like else "standard",
        "categorical_impute": "most_frequent",
        "encoder": "target" if (high_cardinality and task != "clustering") else "onehot",
        "outliers": {"method": "none" if tree_like else "iqr", "action": "clip", "threshold": 1.5},
        "dimensionality": {"method": "none", "n_components": 2},
        "feature_selection": {"method": "none", "k": 10},
        "imbalance": {"method": "none", "ratio": 1.0, "k_neighbors": 5},
    }
    if profile.is_imbalanced and task == "classification":
        config["imbalance"] = (
            {"method": "class_weight", "ratio": 1.0, "k_neighbors": 5}
            if spec.family in {"Boosting", "Ensemble", "Linear"}
            else {"method": "smote", "ratio": 1.0, "k_neighbors": 5}
        )
    if profile.n_cols > 200:
        config["feature_selection"] = {"method": "kbest_f", "k": min(50, profile.n_cols // 2)}
    return config


def _estimate_score(heuristic: float, profile: DataProfile, task: str) -> float:
    """Rough expected headline metric. Deliberately conservative."""
    base = 0.72 if task == "classification" else 0.62
    base += min(0.12, heuristic * 0.02)
    if profile.n_rows > 5_000:
        base += 0.05
    if profile.n_rows < 200:
        base -= 0.08
    if profile.is_imbalanced:
        base -= 0.05
    if profile.total_missing > profile.n_rows * profile.n_cols * 0.1:
        base -= 0.04
    return float(np.clip(base, 0.35, 0.95))


def _estimate_time(spec: registry.ModelSpec, n_rows: int, n_features: int) -> float:
    per_cell = {"fast": 2e-7, "medium": 1.2e-6, "slow": 8e-6}[spec.speed]
    return float(max(0.2, per_cell * max(n_rows, 1) * max(n_features, 1) * 30))


class AutoMLJob(BatchTrainingJob):
    """Train a short-list of models and rank them into a leaderboard."""

    def __init__(
        self,
        state: AppState,
        *,
        model_keys: list[str] | None = None,
        max_models: int = 6,
        tune: bool = False,
        n_iter: int = 10,
    ) -> None:
        if state.dataset is None:
            raise ValueError("Load a dataset before running AutoML.")

        keys = model_keys or registry.recommended_models(
            state.task,
            state.dataset.n_rows,
            len(state.dataset.feature_columns()),
            limit=max_models,
        )
        if not keys:
            raise ValueError(f"No models are available for the '{state.task}' task.")

        tuning = (
            {"strategy": "random", "n_iter": int(n_iter), "scoring": "auto", "space": {}}
            if tune
            else {"strategy": "none"}
        )

        requests = [
            TrainingRequest(
                dataset=state.dataset,
                task=state.task,
                model_key=key,
                params=registry.get(key).defaults(),
                preprocessing=dict(state.preprocessing),
                split=state.split,
                run_name=f"AutoML - {registry.get(key).label}",
                tuning=dict(tuning),
                class_weight=state.preprocessing.get("imbalance", {}).get("method") == "class_weight",
                use_gpu=state.settings.use_gpu,
                n_jobs=state.settings.n_jobs,
                seed=state.settings.random_seed,
                notes="Trained by AutoML",
            )
            for key in keys
        ]
        super().__init__(requests)
        self.model_keys = keys


def leaderboard(runs: list[TrainedRun], *, metric: str | None = None) -> list[dict[str, Any]]:
    """Rank completed runs, best first, for the comparison table."""
    from evaluation.metrics import LOWER_IS_BETTER, format_metric

    if not runs:
        return []

    if metric is None:
        metric = runs[0].primary_metric()[0]
    reverse = metric not in LOWER_IS_BETTER

    def value_of(run: TrainedRun) -> float:
        value = run.metrics.get(metric, float("nan"))
        if not np.isfinite(value):
            return -np.inf if reverse else np.inf
        return float(value)

    ordered = sorted(runs, key=value_of, reverse=reverse)
    return [
        {
            "rank": position,
            "run_id": run.run_id,
            "name": run.name,
            "model": run.model_label,
            "metric": metric,
            "value": run.metrics.get(metric, float("nan")),
            "display": format_metric(metric, run.metrics.get(metric, float("nan"))),
            "fit_seconds": run.fit_seconds,
            "model_bytes": run.model_bytes,
        }
        for position, run in enumerate(ordered, start=1)
    ]
