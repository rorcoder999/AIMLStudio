"""Shared application state.

A single :class:`AppState` instance is created by the main window and handed to
every page.  It owns the loaded dataset, the preprocessing configuration, the
split settings and the list of completed training runs.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.config import Settings
from utils.events import EventBus


@dataclass
class Dataset:
    """A loaded dataset plus everything we inferred about it."""

    name: str
    frame: pd.DataFrame
    kind: str = "tabular"                      # tabular | image | timeseries | text
    source_path: str | None = None
    target: str | None = None
    feature_types: dict[str, str] = field(default_factory=dict)
    datetime_column: str | None = None
    image_root: str | None = None
    notes: str = ""

    @property
    def n_rows(self) -> int:
        return int(self.frame.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.frame.shape[1])

    @property
    def shape_label(self) -> str:
        return f"{self.n_rows:,} rows x {self.n_cols} cols"

    def feature_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c != self.target]

    def columns_of_type(self, *kinds: str) -> list[str]:
        return [
            c
            for c in self.feature_columns()
            if self.feature_types.get(c) in kinds
        ]


@dataclass
class SplitConfig:
    test_size: float = 0.2
    stratify: bool = True
    shuffle: bool = True
    random_state: int = 42
    time_based: bool = False
    cv_method: str = "kfold"                   # kfold | stratified | timeseries | loo | none
    cv_folds: int = 5
    use_cv: bool = False


@dataclass
class TrainedRun:
    """The complete record of one training run."""

    run_id: str
    name: str
    model_key: str
    model_label: str
    task: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    cv_scores: dict[str, list[float]] = field(default_factory=dict)
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    model_bytes: int = 0
    peak_memory_mb: float = 0.0
    created_at: float = field(default_factory=time.time)
    dataset_name: str = ""
    feature_names: list[str] = field(default_factory=list)
    class_labels: list[Any] = field(default_factory=list)
    history: dict[str, list[float]] = field(default_factory=dict)
    tuning_summary: dict[str, Any] | None = None
    notes: str = ""
    seed: int = 42

    # Runtime-only payloads (never JSON-serialised directly).
    estimator: Any = field(default=None, repr=False)
    X_train: Any = field(default=None, repr=False)
    X_test: Any = field(default=None, repr=False)
    y_train: Any = field(default=None, repr=False)
    y_test: Any = field(default=None, repr=False)
    y_pred: Any = field(default=None, repr=False)
    y_proba: Any = field(default=None, repr=False)
    labels_encoder: Any = field(default=None, repr=False)
    saved_path: str | None = None

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]

    def metric(self, key: str, default: float = float("nan")) -> float:
        return float(self.metrics.get(key, default))

    def primary_metric(self) -> tuple[str, float]:
        """The headline metric for this run's task type."""
        order = {
            "classification": ["f1", "accuracy", "roc_auc"],
            "regression": ["r2", "rmse", "mae"],
            "clustering": ["silhouette", "calinski_harabasz"],
        }.get(self.task, [])
        for key in order:
            if key in self.metrics and np.isfinite(self.metrics[key]):
                return key, float(self.metrics[key])
        if self.metrics:
            key = next(iter(self.metrics))
            return key, float(self.metrics[key])
        return "n/a", float("nan")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view used by the ``.aiml`` project format and the database."""
        return {
            "run_id": self.run_id,
            "name": self.name,
            "model_key": self.model_key,
            "model_label": self.model_label,
            "task": self.task,
            "params": _jsonable(self.params),
            "metrics": {k: _finite(v) for k, v in self.metrics.items()},
            "cv_scores": {k: [_finite(x) for x in v] for k, v in self.cv_scores.items()},
            "fit_seconds": self.fit_seconds,
            "predict_seconds": self.predict_seconds,
            "model_bytes": self.model_bytes,
            "peak_memory_mb": self.peak_memory_mb,
            "created_at": self.created_at,
            "dataset_name": self.dataset_name,
            "feature_names": list(self.feature_names),
            "class_labels": _jsonable(self.class_labels),
            "history": {k: [_finite(x) for x in v] for k, v in self.history.items()},
            "tuning_summary": _jsonable(self.tuning_summary),
            "notes": self.notes,
            "seed": self.seed,
            "saved_path": self.saved_path,
        }


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of numpy/pandas scalars into JSON primitives."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, pd.Series)):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class AppState:
    """Mutable state shared by every page, with change notifications."""

    def __init__(self, settings: Settings | None = None, bus: EventBus | None = None) -> None:
        self.settings = settings or Settings.load()
        self.bus = bus or EventBus()

        self.dataset: Dataset | None = None
        self.raw_dataset: Dataset | None = None       # pre-preprocessing snapshot
        self.task: str = "classification"
        self.split = SplitConfig(
            test_size=self.settings.default_test_size,
            cv_folds=self.settings.default_cv_folds,
            random_state=self.settings.random_seed,
        )
        self.preprocessing: dict[str, Any] = default_preprocessing(self.settings)
        self.selected_model: str | None = None
        self.model_params: dict[str, Any] = {}
        self.tuning: dict[str, Any] = {"strategy": "none", "n_iter": 20, "scoring": "auto", "space": {}}
        self.runs: list[TrainedRun] = []
        self.scenario: str | None = None
        self.project_path: str | None = None
        self.last_action: str = "Studio ready"
        self.dirty: bool = False

    # ------------------------------------------------------------------ dataset
    def set_dataset(self, dataset: Dataset, *, publish: bool = True) -> None:
        from utils.events import DATASET_LOADED

        self.dataset = dataset
        self.raw_dataset = dataset
        self.dirty = True
        if publish:
            self.bus.publish(DATASET_LOADED, dataset=dataset)

    def clear_dataset(self) -> None:
        from utils.events import DATASET_CLEARED

        self.dataset = None
        self.raw_dataset = None
        self.bus.publish(DATASET_CLEARED)

    def set_target(self, column: str | None) -> None:
        from utils.events import TARGET_CHANGED

        if self.dataset is None:
            return
        self.dataset.target = column
        self.dirty = True
        self.bus.publish(TARGET_CHANGED, target=column)

    def infer_task(self) -> str:
        """Guess the task type from the target column's dtype and cardinality."""
        if self.dataset is None or self.dataset.target is None:
            return "clustering"
        series = self.dataset.frame[self.dataset.target]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            unique = series.nunique(dropna=True)
            if unique > 20 or (unique > 2 and not _looks_like_labels(series)):
                return "regression"
        return "classification"

    # --------------------------------------------------------------------- runs
    def add_run(self, run: TrainedRun) -> None:
        from utils.events import RUNS_CHANGED

        self.runs.append(run)
        self.dirty = True
        self.bus.publish(RUNS_CHANGED, runs=self.runs)

    def remove_run(self, run_id: str) -> None:
        from utils.events import RUNS_CHANGED

        self.runs = [r for r in self.runs if r.run_id != run_id]
        self.bus.publish(RUNS_CHANGED, runs=self.runs)

    def get_run(self, run_id: str) -> TrainedRun | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def best_run(self) -> TrainedRun | None:
        """Highest-scoring run using each task's headline metric."""
        candidates = [r for r in self.runs if r.metrics]
        if not candidates:
            return None
        lower_is_better = {"rmse", "mae", "mse", "mape", "davies_bouldin", "log_loss"}

        def score(run: TrainedRun) -> float:
            key, value = run.primary_metric()
            if not np.isfinite(value):
                return -np.inf
            return -value if key in lower_is_better else value

        return max(candidates, key=score)

    # ------------------------------------------------------------------- status
    def status(self, message: str) -> None:
        from utils.events import STATUS

        self.last_action = message
        self.bus.publish(STATUS, message=message)


def default_preprocessing(settings: Settings) -> dict[str, Any]:
    """The preprocessing configuration a fresh project starts with."""
    return {
        "numeric_impute": settings.default_numeric_imputer,
        "numeric_impute_knn_k": 5,
        "scaler": settings.default_scaler,
        "log_transform": [],
        "polynomial_degree": 1,
        "polynomial_interaction_only": False,
        "binning": {"enabled": False, "bins": 5, "strategy": "quantile", "columns": []},
        "categorical_impute": settings.default_categorical_imputer,
        "encoder": settings.default_encoder,
        "max_onehot_cardinality": 20,
        "outliers": {"method": "none", "action": "clip", "threshold": 3.0, "contamination": 0.05},
        "dimensionality": {"method": "none", "n_components": 2},
        "feature_selection": {"method": "none", "k": 10},
        "imbalance": {"method": "none", "ratio": 1.0, "k_neighbors": 5},
        "drop_columns": [],
        "text": {"column": None, "method": "tfidf", "max_features": 5000, "ngram_max": 2},
        "timeseries": {
            "enabled": False,
            "lags": [1, 2, 3],
            "rolling": [3, 7],
            "difference": 0,
            "horizon": 1,
            "exogenous": [],
            "decompose": False,
        },
        "images": {"size": 64, "grayscale": True, "normalize": True, "augment": []},
    }


def _looks_like_labels(series: pd.Series) -> bool:
    """Integer-coded classification targets look like 0..k-1 with no gaps."""
    values = series.dropna().unique()
    if len(values) == 0:
        return False
    try:
        as_int = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return True
    if not np.allclose(as_int, np.round(as_int)):
        return False
    return bool(as_int.min() >= 0 and as_int.max() < 50)
