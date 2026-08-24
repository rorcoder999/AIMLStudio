"""The training engine.

Training runs on a worker thread and reports back through a queue, so the Tk
event loop keeps repainting while a model fits.  The UI polls
:meth:`TrainingJob.drain` from an ``after`` callback; nothing touches a widget
from the worker thread.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, learning_curve

from evaluation import metrics as metric_utils
from models import registry
from preprocessing import pipeline as pipeline_utils
from preprocessing import splitting
from utils.state import AppState, Dataset, SplitConfig, TrainedRun


@dataclass
class TrainingRequest:
    """Everything one training run needs, captured before the thread starts."""

    dataset: Dataset
    task: str
    model_key: str
    params: dict[str, Any]
    preprocessing: dict[str, Any]
    split: SplitConfig
    run_name: str = ""
    tuning: dict[str, Any] = field(default_factory=lambda: {"strategy": "none"})
    class_weight: bool = False
    use_gpu: bool = False
    n_jobs: int = -1
    seed: int = 42
    compute_learning_curve: bool = False
    compute_size: bool = True          # joblib-serialise the pipeline to report its size
    notes: str = ""


@dataclass
class ProgressEvent:
    kind: str                                  # status | progress | epoch | finished | failed | log
    message: str = ""
    fraction: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)


class TrainingJob:
    """A cancellable training run executing on a background thread."""

    def __init__(self, request: TrainingRequest) -> None:
        self.request = request
        self.events: queue.Queue[ProgressEvent] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.run: TrainedRun | None = None
        self.error: str | None = None
        self.started_at: float = 0.0
        self._epoch_history: dict[str, list[float]] = {}

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, name="aiml-training", daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self._stop.set()
        self.emit("status", "Interrupting after the current step...")

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def drain(self) -> list[ProgressEvent]:
        """Collect every event queued since the last poll (called from the UI thread)."""
        collected: list[ProgressEvent] = []
        while True:
            try:
                collected.append(self.events.get_nowait())
            except queue.Empty:
                break
        return collected

    def emit(self, kind: str, message: str = "", fraction: float | None = None, **payload: Any) -> None:
        self.events.put(ProgressEvent(kind=kind, message=message, fraction=fraction, payload=payload))

    # ------------------------------------------------------------ the worker
    def _run(self) -> None:
        try:
            run = self._execute()
            if self._stop.is_set() and run is None:
                self.emit("failed", "Training was interrupted before a model finished.")
                return
            self.run = run
            self.emit("finished", f"Finished in {run.fit_seconds:.2f}s", fraction=1.0, run=run)
        except Exception as exc:  # surfaced to the user, never a bare traceback
            self.error = _friendly_error(exc)
            self.emit("failed", self.error)

    def _execute(self) -> TrainedRun:
        request = self.request
        self.emit("status", "Preparing data...", fraction=0.02)

        frame, prep_log = pipeline_utils.apply_frame_level_steps(
            request.dataset.frame,
            request.preprocessing,
            target=request.dataset.target,
            feature_types=request.dataset.feature_types,
        )
        for line in prep_log:
            self.emit("log", line)

        working = Dataset(
            name=request.dataset.name,
            frame=frame,
            kind=request.dataset.kind,
            source_path=request.dataset.source_path,
            target=request.dataset.target,
            feature_types=dict(request.dataset.feature_types),
            datetime_column=request.dataset.datetime_column,
        )

        if self._timeseries_enabled(working):
            self._build_timeseries_features(working)

        if request.task == "clustering":
            return self._run_clustering(working)
        return self._run_supervised(working)

    # ------------------------------------------------------------ timeseries
    def _timeseries_enabled(self, dataset: Dataset) -> bool:
        config = self.request.preprocessing.get("timeseries", {})
        return bool(
            dataset.kind == "timeseries"
            and dataset.target
            and config.get("enabled", False)
            and self.request.task == "regression"
        )

    def _build_timeseries_features(self, dataset: Dataset) -> None:
        """Replace the frame with a lag/rolling feature table for forecasting.

        Without this the model would see same-timestamp columns (today's high and
        low when predicting today's close), which is leakage rather than
        forecasting.  Only past values and explicitly listed exogenous columns
        survive.
        """
        from preprocessing.timeseries import build_supervised_frame

        config = self.request.preprocessing.get("timeseries", {})
        assert dataset.target is not None

        exogenous = [
            c for c in config.get("exogenous", [])
            if c in dataset.frame.columns and c != dataset.target
        ]
        frame, log = build_supervised_frame(
            dataset.frame,
            dataset.target,
            lags=config.get("lags", [1, 2, 3]),
            rolling=config.get("rolling", []),
            difference=int(config.get("difference", 0)),
            datetime_column=dataset.datetime_column,
            horizon=int(config.get("horizon", 1)),
            extra_columns=exogenous,
        )
        for line in log:
            self.emit("log", line)
        if not exogenous:
            self.emit("log", "Using past values only - contemporaneous columns were excluded to avoid leakage")

        if len(frame) < 10:
            raise ValueError(
                "Too few rows survived time-series feature building.\n"
                "Reduce the lag or rolling-window sizes."
            )

        dataset.frame = frame
        dataset.feature_types = {c: "numeric" for c in frame.columns}
        dataset.datetime_column = None

    # ------------------------------------------------------------ supervised
    def _run_supervised(self, dataset: Dataset) -> TrainedRun:
        request = self.request
        if not dataset.target:
            raise ValueError("Select a target column before training.")

        self.emit("status", "Splitting into train and test...", fraction=0.05)
        X_train, X_test, y_train, y_test = splitting.split_dataset(
            dataset.frame,
            dataset.target,
            request.split,
            task=request.task,
            datetime_column=dataset.datetime_column,
        )
        self.emit(
            "log",
            f"Split: {len(X_train):,} train / {len(X_test):,} test "
            f"({X_train.shape[1]} raw feature columns)",
        )
        self._check_cancelled()

        spec = registry.get(request.model_key)
        context = {
            "random_state": request.seed,
            "n_jobs": _effective_jobs(request.n_jobs, len(X_train)),
            "class_weight": request.class_weight,
            "use_gpu": request.use_gpu,
            "task": request.task,
            "on_epoch": self._on_epoch,
            "should_stop": lambda: self._stop.is_set(),
        }

        params = spec.coerce(request.params)
        estimator = spec.build(params, context)
        pipe = pipeline_utils.assemble_full_pipeline(
            dataset,
            request.preprocessing,
            estimator,
            task=request.task,
            feature_columns=list(X_train.columns),
            random_state=request.seed,
        )

        tuning_summary: dict[str, Any] | None = None
        strategy = (request.tuning or {}).get("strategy", "none")
        if strategy != "none":
            from training import tuning as tuning_module

            self.emit("status", f"Hyperparameter search ({strategy})...", fraction=0.1)
            pipe, tuning_summary, params = tuning_module.run_search(
                pipe,
                spec,
                request.tuning,
                X_train,
                y_train,
                task=request.task,
                split=request.split,
                job=self,
                seed=request.seed,
            )
            self.emit("log", f"Best CV score: {tuning_summary.get('best_score', float('nan')):.4f}")
            self.emit("log", f"Best params: {tuning_summary.get('best_params')}")

        self._check_cancelled()
        self.emit("status", f"Fitting {spec.label}...", fraction=0.3)

        memory = _MemoryWatch()
        memory.start()
        fit_start = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        peak_mb = memory.stop()

        self.emit("status", "Scoring on the held-out test set...", fraction=0.7)
        predict_start = time.perf_counter()
        y_pred = pipe.predict(X_test)
        predict_seconds = time.perf_counter() - predict_start

        y_proba = None
        if request.task == "classification" and hasattr(pipe, "predict_proba"):
            try:
                y_proba = pipe.predict_proba(X_test)
            except Exception:
                y_proba = None

        class_labels: list[Any] = []
        if request.task == "classification":
            model = pipe.named_steps.get("model")
            found = getattr(model, "classes_", None)
            class_labels = list(found) if found is not None else sorted(pd.unique(y_train))

        feature_names = pipeline_utils.get_feature_names(pipe, fallback=X_train.shape[1])
        scores = metric_utils.compute_metrics(
            request.task,
            y_test,
            y_pred,
            y_proba=y_proba,
            n_features=len(feature_names),
            labels=class_labels or None,
        )

        cv_scores: dict[str, list[float]] = {}
        if request.split.use_cv and not self._stop.is_set():
            self.emit("status", "Cross-validating...", fraction=0.8)
            cv_scores = self._cross_validate(pipe, X_train, y_train)

        history: dict[str, list[float]] = dict(self._epoch_history)
        if request.compute_learning_curve and not self._stop.is_set():
            self.emit("status", "Computing the learning curve...", fraction=0.9)
            history.update(self._learning_curve(pipe, X_train, y_train))

        run = TrainedRun(
            run_id=TrainedRun.new_id(),
            name=request.run_name or f"{spec.label}",
            model_key=request.model_key,
            model_label=spec.label,
            task=request.task,
            params=params,
            metrics=scores,
            cv_scores=cv_scores,
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            model_bytes=_estimate_size(pipe) if request.compute_size else 0,
            peak_memory_mb=peak_mb,
            dataset_name=dataset.name,
            feature_names=feature_names,
            class_labels=class_labels,
            history=history,
            tuning_summary=tuning_summary,
            notes=request.notes,
            seed=request.seed,
            estimator=pipe,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
        )
        return run

    # ------------------------------------------------------------ clustering
    def _run_clustering(self, dataset: Dataset) -> TrainedRun:
        request = self.request
        self.emit("status", "Preprocessing features...", fraction=0.15)

        feature_columns = [c for c in dataset.frame.columns if c != dataset.target]
        X = dataset.frame[feature_columns]

        spec = registry.get(request.model_key)
        params = spec.coerce(request.params)
        estimator = spec.build(params, {"random_state": request.seed, "n_jobs": request.n_jobs})

        preprocessor = pipeline_utils.build_preprocessor(
            dataset, request.preprocessing, task="clustering", feature_columns=feature_columns
        )

        memory = _MemoryWatch()
        memory.start()
        fit_start = time.perf_counter()
        transformed = preprocessor.fit_transform(X)
        self.emit("status", f"Fitting {spec.label}...", fraction=0.5)

        if hasattr(estimator, "fit_predict"):
            labels = estimator.fit_predict(transformed)
        else:
            estimator.fit(transformed)
            labels = estimator.predict(transformed)
        fit_seconds = time.perf_counter() - fit_start
        peak_mb = memory.stop()

        self.emit("status", "Scoring the clustering...", fraction=0.85)
        scores = metric_utils.clustering_metrics(transformed, labels)

        from sklearn.pipeline import Pipeline

        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        feature_names = pipeline_utils.get_feature_names(pipe, fallback=np.asarray(transformed).shape[1])

        return TrainedRun(
            run_id=TrainedRun.new_id(),
            name=request.run_name or spec.label,
            model_key=request.model_key,
            model_label=spec.label,
            task="clustering",
            params=params,
            metrics=scores,
            fit_seconds=fit_seconds,
            predict_seconds=0.0,
            model_bytes=_estimate_size(pipe) if request.compute_size else 0,
            peak_memory_mb=peak_mb,
            dataset_name=dataset.name,
            feature_names=feature_names,
            notes=request.notes,
            seed=request.seed,
            estimator=pipe,
            X_train=X,
            X_test=X,
            y_pred=labels,
        )

    # --------------------------------------------------------------- helpers
    def _on_epoch(self, epoch: int, logs: dict[str, float]) -> None:
        """Callback handed to Keras so the live chart updates during training."""
        for key, value in logs.items():
            self._epoch_history.setdefault(key, []).append(float(value))
        total = max(1, int(self.request.params.get("epochs", 50)))
        self.emit(
            "epoch",
            f"Epoch {epoch}/{total}",
            fraction=0.3 + 0.4 * min(1.0, epoch / total),
            epoch=epoch,
            logs=logs,
            history=dict(self._epoch_history),
        )

    def _cross_validate(self, pipe: Any, X, y) -> dict[str, list[float]]:  # noqa: N803
        request = self.request
        cv = splitting.make_cv(request.split, task=request.task, y=y)
        scoring = (
            ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"]
            if request.task == "classification"
            else ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]
        )
        try:
            results = cross_validate(
                pipe, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan
            )
        except Exception as exc:
            self.emit("log", f"Cross-validation skipped: {exc}")
            return {}
        return {
            key.replace("test_", ""): [float(v) for v in values]
            for key, values in results.items()
            if key.startswith("test_")
        }

    def _learning_curve(self, pipe: Any, X, y) -> dict[str, list[float]]:  # noqa: N803
        try:
            sizes = splitting.learning_curve_sizes(len(X))
            cv = splitting.make_cv(self.request.split, task=self.request.task, y=y)
            scoring = "f1_weighted" if self.request.task == "classification" else "r2"
            train_sizes, train_scores, test_scores = learning_curve(
                pipe, X, y, train_sizes=sizes, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan
            )
            return {
                "lc_sizes": [float(v) for v in train_sizes],
                "lc_train": [float(v) for v in np.nanmean(train_scores, axis=1)],
                "lc_validation": [float(v) for v in np.nanmean(test_scores, axis=1)],
            }
        except Exception as exc:
            self.emit("log", f"Learning curve skipped: {exc}")
            return {}

    def _check_cancelled(self) -> None:
        if self._stop.is_set():
            raise InterruptedError("Training was interrupted.")


class BatchTrainingJob(TrainingJob):
    """Train several models one after another, emitting a run for each."""

    def __init__(self, requests: list[TrainingRequest]) -> None:
        if not requests:
            raise ValueError("No models were selected for batch training.")
        super().__init__(requests[0])
        self.requests = requests
        self.runs: list[TrainedRun] = []

    def _run(self) -> None:
        total = len(self.requests)
        for index, request in enumerate(self.requests, start=1):
            if self._stop.is_set():
                self.emit("log", f"Stopped after {index - 1} of {total} models.")
                break
            self.request = request
            self._epoch_history = {}
            spec_label = registry.get(request.model_key).label
            self.emit(
                "status",
                f"[{index}/{total}] {spec_label}",
                fraction=(index - 1) / total,
                model_index=index,
                model_total=total,
            )
            try:
                run = self._execute()
                self.runs.append(run)
                key, value = run.primary_metric()
                self.emit(
                    "log",
                    f"{spec_label}: {key} = {metric_utils.format_metric(key, value)} "
                    f"({run.fit_seconds:.2f}s)",
                )
                self.emit("model_done", spec_label, fraction=index / total, run=run)
            except Exception as exc:
                self.emit("log", f"{spec_label} failed: {_friendly_error(exc)}")

        if not self.runs:
            self.emit("failed", "No model finished training. Check the log for details.")
            return
        self.run = max(self.runs, key=lambda r: r.primary_metric()[1] if np.isfinite(r.primary_metric()[1]) else -np.inf)
        self.emit(
            "finished",
            f"Trained {len(self.runs)} model(s)",
            fraction=1.0,
            run=self.run,
            runs=self.runs,
        )


def build_request(state: AppState, *, model_key: str | None = None, **overrides: Any) -> TrainingRequest:
    """Assemble a :class:`TrainingRequest` from the current application state."""
    if state.dataset is None:
        raise ValueError("Load a dataset first.")
    key = model_key or state.selected_model
    if not key:
        raise ValueError("Select a model first.")

    request = TrainingRequest(
        dataset=state.dataset,
        task=state.task,
        model_key=key,
        params=dict(state.model_params) if key == state.selected_model else registry.get(key).defaults(),
        preprocessing=dict(state.preprocessing),
        split=state.split,
        tuning=dict(state.tuning),
        class_weight=state.preprocessing.get("imbalance", {}).get("method") == "class_weight",
        use_gpu=state.settings.use_gpu,
        n_jobs=state.settings.n_jobs,
        seed=state.settings.random_seed,
    )
    for name, value in overrides.items():
        setattr(request, name, value)
    return request


class _MemoryWatch:
    """Sample the process's resident memory on a background thread while fitting.

    ``tracemalloc`` would be more precise but slows pure-Python estimator code by
    roughly 4x, which is far too expensive to have switched on during every run.
    """

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline = 0.0
        self._peak = 0.0
        self._process = None

    def start(self) -> None:
        try:
            import psutil

            self._process = psutil.Process()
            self._baseline = self._process.memory_info().rss / 1024 / 1024
            self._peak = self._baseline
        except Exception:
            return  # psutil is optional; memory simply reports 0
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._peak = max(self._peak, self._process.memory_info().rss / 1024 / 1024)
            except Exception:
                return

    def stop(self) -> float:
        """Stop sampling and return the peak increase in MB."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._process is None:
            return 0.0
        try:
            self._peak = max(self._peak, self._process.memory_info().rss / 1024 / 1024)
        except Exception:
            pass
        return max(0.0, self._peak - self._baseline)


def _effective_jobs(requested: int, n_samples: int) -> int:
    """Parallelism only pays off above a few thousand rows.

    Spinning up joblib workers costs seconds on Windows, which dwarfs the fit
    time for small datasets, so single-threaded is genuinely faster there.
    """
    if n_samples < 5_000:
        return 1
    return requested


def _estimate_size(estimator: Any) -> int:
    """Serialized size in bytes, used for the model-size column."""
    import io

    import joblib

    buffer = io.BytesIO()
    try:
        joblib.dump(estimator, buffer)
        return buffer.tell()
    except Exception:
        return 0


def _friendly_error(exc: Exception) -> str:
    """Turn common scikit-learn failures into something actionable."""
    text = str(exc)
    if isinstance(exc, InterruptedError):
        return "Training was interrupted."
    if "Input y contains NaN" in text or "contains NaN" in text:
        return (
            "The data still contains missing values.\n"
            "Set a missing-value strategy on the Preprocessing page, or drop the affected rows."
        )
    if "could not convert string to float" in text:
        return (
            "A text column reached the model unencoded.\n"
            "Choose an encoding on the Preprocessing page, or drop that column."
        )
    if "n_splits" in text and "greater than the number" in text:
        return (
            "There are not enough samples per class for the requested number of CV folds.\n"
            "Lower the fold count on the Train page."
        )
    if "Unknown label type" in text:
        return (
            "This target looks continuous but the task is set to classification.\n"
            "Switch the task to Regression, or bin the target into classes."
        )
    if "Found array with 0 sample" in text:
        return "Every row was filtered out by preprocessing. Relax the outlier or missing-value settings."
    if "negative" in text.lower() and "MultinomialNB" in text:
        return (
            "Multinomial Naive Bayes needs non-negative features.\n"
            "Use min-max scaling instead of standardisation, or pick a different model."
        )
    return f"{type(exc).__name__}: {text}"
