"""The ``.aiml`` project format and model export.

A project file is JSON: dataset reference (or inlined data for small tables),
preprocessing configuration, split settings, every run's metadata, and the
environment snapshot.  Fitted estimators are large and binary, so they live
beside the project in a sibling ``<name>_models/`` folder and are referenced by
path.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from utils import optional
from utils.config import APP_VERSION, PROJECT_EXTENSION, environment_snapshot
from utils.state import AppState, Dataset, SplitConfig, TrainedRun

FORMAT_VERSION = 1
INLINE_ROW_LIMIT = 20_000       # tables up to this size are embedded in the file

EXPORT_FORMATS = {
    "pkl": "Pickle (.pkl) - scikit-learn pipeline",
    "joblib": "Joblib (.joblib) - compressed pipeline",
    "h5": "HDF5 (.h5) - Keras model",
    "onnx": "ONNX (.onnx) - portable inference",
}


class ProjectError(Exception):
    """Raised with a user-facing message when a project cannot be saved or loaded."""


def _models_dir(project_path: Path) -> Path:
    return project_path.with_suffix("") .parent / f"{project_path.stem}_models"


def save_project(state: AppState, path: str | Path, *, include_models: bool = True) -> Path:
    """Write the whole experiment to ``path``.

    Returns the resolved path actually written.
    """
    path = Path(path)
    if path.suffix != PROJECT_EXTENSION:
        path = path.with_suffix(PROJECT_EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)

    document: dict[str, Any] = {
        "format": "aiml-studio-project",
        "format_version": FORMAT_VERSION,
        "app_version": APP_VERSION,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "task": state.task,
        "scenario": state.scenario,
        "preprocessing": state.preprocessing,
        "split": _split_to_dict(state.split),
        "tuning": state.tuning,
        "selected_model": state.selected_model,
        "model_params": state.model_params,
        "settings": {
            "random_seed": state.settings.random_seed,
            "theme": state.settings.theme,
            "n_jobs": state.settings.n_jobs,
        },
        "environment": environment_snapshot(),
        "dataset": _dataset_to_dict(state.dataset),
        "runs": [],
    }

    model_folder = _models_dir(path)
    if include_models and state.runs:
        model_folder.mkdir(parents=True, exist_ok=True)

    for run in state.runs:
        entry = run.to_dict()
        if include_models and run.estimator is not None:
            model_path = model_folder / f"{run.run_id}.joblib"
            try:
                joblib.dump(run.estimator, model_path, compress=3)
                entry["model_file"] = str(model_path.relative_to(path.parent))
            except Exception as exc:
                entry["model_file"] = None
                entry["model_error"] = f"Could not serialise: {exc}"
        document["runs"].append(entry)

    try:
        path.write_text(json.dumps(document, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        raise ProjectError(f"Could not write '{path.name}': {exc}") from exc

    state.project_path = str(path)
    state.dirty = False
    return path


def load_project(path: str | Path, state: AppState) -> dict[str, Any]:
    """Restore a project into ``state``.  Returns a report of what was loaded."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectError(f"Could not read '{path.name}': {exc}") from exc

    if document.get("format") != "aiml-studio-project":
        raise ProjectError(f"'{path.name}' is not an AI/ML Studio project file.")

    report: dict[str, Any] = {"warnings": [], "runs_loaded": 0, "models_loaded": 0}

    state.task = document.get("task", "classification")
    state.scenario = document.get("scenario")
    state.preprocessing.update(document.get("preprocessing", {}))
    state.split = _split_from_dict(document.get("split", {}))
    state.tuning = document.get("tuning", {"strategy": "none"})
    state.selected_model = document.get("selected_model")
    state.model_params = document.get("model_params", {})

    dataset = _dataset_from_dict(document.get("dataset"), report)
    if dataset is not None:
        state.set_dataset(dataset, publish=False)

    state.runs = []
    for entry in document.get("runs", []):
        run = _run_from_dict(entry)
        model_file = entry.get("model_file")
        if model_file:
            candidate = (path.parent / model_file).resolve()
            if candidate.exists():
                try:
                    run.estimator = joblib.load(candidate)
                    report["models_loaded"] += 1
                except Exception as exc:
                    report["warnings"].append(f"Could not load the model for '{run.name}': {exc}")
            else:
                report["warnings"].append(f"Model file missing for '{run.name}': {model_file}")
        state.runs.append(run)
        report["runs_loaded"] += 1

    saved_environment = document.get("environment", {})
    current = environment_snapshot()
    for library, version in (saved_environment.get("libraries") or {}).items():
        installed = (current.get("libraries") or {}).get(library)
        if installed and installed != version:
            report["warnings"].append(f"{library} was {version} when saved, now {installed}")

    state.project_path = str(path)
    state.dirty = False
    report["environment"] = saved_environment
    return report


# ------------------------------------------------------------------ (de)serialise
def _split_to_dict(split: SplitConfig) -> dict[str, Any]:
    return {
        "test_size": split.test_size,
        "stratify": split.stratify,
        "shuffle": split.shuffle,
        "random_state": split.random_state,
        "time_based": split.time_based,
        "cv_method": split.cv_method,
        "cv_folds": split.cv_folds,
        "use_cv": split.use_cv,
    }


def _split_from_dict(data: dict[str, Any]) -> SplitConfig:
    config = SplitConfig()
    for key, value in data.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def _dataset_to_dict(dataset: Dataset | None) -> dict[str, Any] | None:
    if dataset is None:
        return None
    payload: dict[str, Any] = {
        "name": dataset.name,
        "kind": dataset.kind,
        "source_path": dataset.source_path,
        "target": dataset.target,
        "feature_types": dataset.feature_types,
        "datetime_column": dataset.datetime_column,
        "image_root": dataset.image_root,
        "notes": dataset.notes,
        "shape": [dataset.n_rows, dataset.n_cols],
    }
    if dataset.n_rows <= INLINE_ROW_LIMIT:
        payload["inline_data"] = json.loads(
            dataset.frame.to_json(orient="split", date_format="iso", index=False)
        )
    return payload


def _dataset_from_dict(data: dict[str, Any] | None, report: dict[str, Any]) -> Dataset | None:
    if not data:
        return None

    frame: pd.DataFrame | None = None
    if data.get("inline_data"):
        payload = data["inline_data"]
        frame = pd.DataFrame(payload["data"], columns=payload["columns"])
    elif data.get("source_path"):
        source = Path(data["source_path"])
        if source.exists():
            from dataio.loaders import load_any

            try:
                frame = load_any(source).frame
                report["warnings"].append(f"Data reloaded from {source.name}")
            except Exception as exc:
                report["warnings"].append(f"Could not reload '{source.name}': {exc}")
        else:
            report["warnings"].append(
                f"The original data file is missing: {data['source_path']}\n"
                "Load the data again to retrain, or work with the saved results only."
            )

    if frame is None:
        return None

    # Restore the dtypes we inferred at save time.
    for column, kind in (data.get("feature_types") or {}).items():
        if kind == "datetime" and column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")

    dataset = Dataset(
        name=data.get("name", "dataset"),
        frame=frame,
        kind=data.get("kind", "tabular"),
        source_path=data.get("source_path"),
        target=data.get("target"),
        feature_types=data.get("feature_types", {}),
        datetime_column=data.get("datetime_column"),
        image_root=data.get("image_root"),
        notes=data.get("notes", ""),
    )
    return dataset


def _run_from_dict(entry: dict[str, Any]) -> TrainedRun:
    run = TrainedRun(
        run_id=entry.get("run_id", TrainedRun.new_id()),
        name=entry.get("name", "run"),
        model_key=entry.get("model_key", ""),
        model_label=entry.get("model_label", ""),
        task=entry.get("task", "classification"),
        params=entry.get("params", {}),
        metrics={k: v for k, v in (entry.get("metrics") or {}).items() if v is not None},
        cv_scores=entry.get("cv_scores", {}),
        fit_seconds=entry.get("fit_seconds", 0.0),
        predict_seconds=entry.get("predict_seconds", 0.0),
        model_bytes=entry.get("model_bytes", 0),
        peak_memory_mb=entry.get("peak_memory_mb", 0.0),
        created_at=entry.get("created_at", 0.0),
        dataset_name=entry.get("dataset_name", ""),
        feature_names=entry.get("feature_names", []),
        class_labels=entry.get("class_labels", []),
        history=entry.get("history", {}),
        tuning_summary=entry.get("tuning_summary"),
        notes=entry.get("notes", ""),
        seed=entry.get("seed", 42),
    )
    run.saved_path = entry.get("saved_path")
    return run


# ---------------------------------------------------------------- model export
def export_model(
    run: TrainedRun, path: str | Path, *, fmt: str = "pkl"
) -> tuple[Path, int]:
    """Serialize a fitted pipeline.  Returns ``(path, size_in_bytes)``."""
    if run.estimator is None:
        raise ProjectError(
            "This run has no fitted model in memory.\n"
            "Retrain it, or load a project that was saved with its models."
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt in {"pkl", "joblib"}:
        joblib.dump(run.estimator, path, compress=3 if fmt == "joblib" else 0)
    elif fmt == "h5":
        _export_keras(run, path)
    elif fmt == "onnx":
        _export_onnx(run, path)
    else:
        raise ProjectError(f"Unknown export format '{fmt}'.")

    return path, path.stat().st_size


def _export_keras(run: TrainedRun, path: Path) -> None:
    model = run.estimator
    if hasattr(model, "named_steps"):
        model = model.named_steps.get("model", model)
    inner = getattr(model, "model_", None)
    if inner is None:
        raise ProjectError(
            "HDF5 export is only available for Keras models.\n"
            f"'{run.model_label}' is a scikit-learn estimator - use .pkl or .joblib instead."
        )
    inner.save(str(path))


def _export_onnx(run: TrainedRun, path: Path) -> None:
    if not optional.has("onnx"):
        raise ProjectError(
            optional.missing_reason("onnx")
            + "\n\nONNX export also needs 'onnxruntime' to verify the result."
        )
    from skl2onnx import to_onnx  # type: ignore[import-not-found]

    if run.X_train is None:
        raise ProjectError("ONNX export needs the training data to infer input types.")

    import numpy as np

    sample = run.X_train.head(1) if hasattr(run.X_train, "head") else run.X_train[:1]
    try:
        model = to_onnx(run.estimator, np.asarray(sample, dtype=np.float32))
    except Exception as exc:
        raise ProjectError(
            f"This pipeline cannot be converted to ONNX: {exc}\n"
            "Custom transformers and gradient-boosting wrappers are often unsupported."
        ) from exc
    path.write_bytes(model.SerializeToString())


def export_predictions(
    run: TrainedRun, path: str | Path, *, include_probabilities: bool = True
) -> Path:
    """Write the test-set predictions to CSV."""
    if run.y_pred is None:
        raise ProjectError("This run has no predictions to export.")

    path = Path(path)
    frame = pd.DataFrame({"predicted": pd.Series(run.y_pred).reset_index(drop=True)})
    if run.y_test is not None:
        frame.insert(0, "actual", pd.Series(run.y_test).reset_index(drop=True))
        if run.task == "regression":
            frame["residual"] = frame["actual"].astype(float) - frame["predicted"].astype(float)
        else:
            frame["correct"] = frame["actual"].astype(str) == frame["predicted"].astype(str)

    if include_probabilities and run.y_proba is not None:
        labels = run.class_labels or list(range(run.y_proba.shape[1]))
        for index, label in enumerate(labels[: run.y_proba.shape[1]]):
            frame[f"proba_{label}"] = run.y_proba[:, index]

    frame.to_csv(path, index=False)
    return path


def duplicate_project(source: str | Path, destination: str | Path) -> Path:
    """Copy a project and its model folder to a new location."""
    source, destination = Path(source), Path(destination)
    if destination.suffix != PROJECT_EXTENSION:
        destination = destination.with_suffix(PROJECT_EXTENSION)
    shutil.copy2(source, destination)

    source_models = _models_dir(source)
    if source_models.exists():
        shutil.copytree(source_models, _models_dir(destination), dirs_exist_ok=True)
    return destination
