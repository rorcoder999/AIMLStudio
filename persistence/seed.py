"""Seed the experiment database with a few real runs.

Rather than inserting fabricated numbers, this actually trains small models on
the bundled scenarios, so the history, the model registry and the warm-start
suggestions all contain genuine results from the moment the studio first opens.

Run standalone with:

    python -m persistence.seed
"""

from __future__ import annotations

import time
from typing import Any

from persistence.db import Database, get_database
from utils.config import MODELS_DIR
from utils.state import AppState

# (scenario key, [model keys]) - fast models only, so first launch stays snappy.
SEED_PLAN = [
    ("iris", ["logistic_regression", "random_forest_classifier", "gaussian_nb"]),
    ("titanic", ["logistic_regression", "random_forest_classifier"]),
    ("housing", ["ridge", "random_forest_regressor"]),
    ("customers", ["kmeans"]),
]


def is_empty(database: Database | None = None) -> bool:
    database = database or get_database()
    try:
        return database.statistics()["experiments"] == 0
    except Exception:
        return False


def seed(database: Database | None = None, *, register_models: bool = True,
         verbose: bool = False) -> dict[str, int]:
    """Train the seed plan and record it. Returns a count summary."""
    from persistence.project import export_model
    from scenarios.templates import apply_scenario, get_scenario
    from training.trainer import TrainingJob, build_request

    database = database or get_database()
    summary = {"experiments": 0, "runs": 0, "models": 0, "failed": 0}

    for scenario_key, model_keys in SEED_PLAN:
        state = AppState()
        try:
            apply_scenario(state, scenario_key)
        except Exception as exc:
            if verbose:
                print(f"  skipped {scenario_key}: {exc}")
            summary["failed"] += 1
            continue

        if state.dataset is None:
            continue

        scenario = get_scenario(scenario_key)
        experiment_id = database.create_experiment(
            name=f"{scenario.title} (seed)",
            task=state.task,
            dataset_name=state.dataset.name,
            dataset_path=state.dataset.source_path,
            n_rows=state.dataset.n_rows,
            n_features=len(state.dataset.feature_columns()),
            target_column=state.dataset.target,
            scenario=scenario_key,
            seed=state.settings.random_seed,
            preprocessing=state.preprocessing,
            notes="Created automatically on first launch so the history is not empty.",
        )
        summary["experiments"] += 1

        best_run = None
        for model_key in model_keys:
            try:
                job = TrainingJob(build_request(state, model_key=model_key))
                job.start()
                while job.running:
                    job.drain()
                    time.sleep(0.01)
                job.drain()
            except Exception as exc:
                if verbose:
                    print(f"  {model_key} failed: {exc}")
                summary["failed"] += 1
                continue

            if job.run is None:
                summary["failed"] += 1
                continue

            database.add_run(experiment_id, job.run, n_rows=state.dataset.n_rows)
            summary["runs"] += 1
            state.add_run(job.run)

            if verbose:
                key, value = job.run.primary_metric()
                print(f"  {scenario_key:<12} {job.run.model_label:<24} {key}={value:.4f}")

            if best_run is None or _better(job.run, best_run):
                best_run = job.run

        if register_models and best_run is not None:
            try:
                path = MODELS_DIR / f"seed_{scenario_key}_{best_run.model_key}.joblib"
                written, size = export_model(best_run, path, fmt="joblib")
                database.register_model(
                    name=f"{scenario.title} - {best_run.model_label}",
                    file_path=str(written),
                    file_format="joblib",
                    file_bytes=size,
                    run=best_run,
                    dataset_name=state.dataset.name,
                    notes="Best seed run for this scenario.",
                )
                summary["models"] += 1
            except Exception as exc:
                if verbose:
                    print(f"  could not register the model for {scenario_key}: {exc}")

    return summary


def _better(candidate: Any, incumbent: Any) -> bool:
    from evaluation.metrics import LOWER_IS_BETTER

    key, value = candidate.primary_metric()
    _, current = incumbent.primary_metric()
    if value != value:                       # NaN
        return False
    if current != current:
        return True
    return value < current if key in LOWER_IS_BETTER else value > current


def seed_if_empty(verbose: bool = False) -> dict[str, int] | None:
    """Seed only when the database has no experiments yet."""
    database = get_database()
    if not is_empty(database):
        return None
    return seed(database, verbose=verbose)


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    print("Seeding the experiment database...")
    result = seed(verbose=True)
    print(
        f"\nDone: {result['experiments']} experiments, {result['runs']} runs, "
        f"{result['models']} registered models"
        + (f", {result['failed']} failures" if result["failed"] else "")
    )
