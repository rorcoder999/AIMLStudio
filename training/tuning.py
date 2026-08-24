"""Hyperparameter search: grid, random and Bayesian optimisation.

All three search the *pipeline*, addressing estimator parameters as
``model__<name>``, so preprocessing is refitted inside every fold and no
information leaks from the validation split.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from models.registry import ModelSpec, ParamSpec
from preprocessing import splitting
from utils import optional
from utils.state import SplitConfig

STRATEGIES = {
    "none": "No search (use the values above)",
    "grid": "Grid search",
    "random": "Random search",
    "bayes": "Bayesian optimisation",
}


class TuningError(Exception):
    """Raised with a user-facing message when a search cannot run."""


def default_space(spec: ModelSpec, *, points: int = 3) -> dict[str, list[Any]]:
    """A reasonable starting grid, pre-filled into the tuning UI."""
    space: dict[str, list[Any]] = {}
    for param in spec.tunable_params():
        values = param.grid_values(points)
        if len(values) > 1:
            space[param.name] = values
    return space


def grid_size(space: dict[str, list[Any]]) -> int:
    total = 1
    for values in space.values():
        total *= max(1, len(values))
    return total


def describe_space(space: dict[str, list[Any]]) -> list[str]:
    return [f"{name}: {_compact(values)}" for name, values in space.items()]


def _compact(values: list[Any], limit: int = 6) -> str:
    text = ", ".join(str(v) for v in values[:limit])
    return text + (f", ... ({len(values)} values)" if len(values) > limit else "")


def run_search(
    pipe: Any,
    spec: ModelSpec,
    config: dict[str, Any],
    X_train,  # noqa: N803
    y_train,
    *,
    task: str,
    split: SplitConfig,
    job: Any = None,
    seed: int = 42,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Run the configured search.

    Returns ``(best_pipeline, summary, best_params)`` where ``best_params`` uses
    the plain hyperparameter names (no ``model__`` prefix).
    """
    strategy = config.get("strategy", "none")
    space = config.get("space") or default_space(spec)
    if not space:
        raise TuningError(f"{spec.label} has no tunable parameters to search.")

    scoring = config.get("scoring", "auto")
    if scoring in {"auto", "", None}:
        scoring = splitting.default_scoring(task)

    cv = splitting.make_cv(
        SplitConfig(
            cv_method=split.cv_method,
            cv_folds=max(2, min(int(split.cv_folds), 5)),
            random_state=seed,
            shuffle=split.shuffle,
        ),
        task=task,
        y=y_train,
    )

    prefixed = {f"model__{name}": values for name, values in space.items()}
    started = time.perf_counter()

    if strategy == "grid":
        searcher = _grid_search(pipe, prefixed, cv, scoring, config, job)
    elif strategy == "random":
        searcher = _random_search(pipe, prefixed, cv, scoring, config, seed, job)
    elif strategy == "bayes":
        return _bayes_search(pipe, spec, space, cv, scoring, config, X_train, y_train, seed, job, started)
    else:
        raise TuningError(f"Unknown search strategy '{strategy}'.")

    if job is not None:
        job.emit("status", f"{STRATEGIES[strategy]}: fitting candidates...", fraction=0.15)

    searcher.fit(X_train, y_train)
    elapsed = time.perf_counter() - started

    best_params = {k.replace("model__", ""): v for k, v in searcher.best_params_.items()}
    summary = {
        "strategy": strategy,
        "scoring": scoring,
        "best_score": float(searcher.best_score_),
        "best_params": best_params,
        "n_candidates": len(searcher.cv_results_["params"]),
        "elapsed_seconds": elapsed,
        "top_results": _top_results(searcher.cv_results_),
    }
    return searcher.best_estimator_, summary, best_params


def _grid_search(pipe, space, cv, scoring, config, job):
    total = grid_size({k: v for k, v in space.items()})
    limit = int(config.get("max_candidates", 200))
    if total > limit:
        raise TuningError(
            f"This grid has {total:,} combinations, above the {limit:,} limit.\n"
            "Trim the value lists, or switch to random search / Bayesian optimisation."
        )
    if job is not None:
        job.emit("log", f"Grid search over {total:,} combinations")
    return GridSearchCV(pipe, space, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan, refit=True)


def _random_search(pipe, space, cv, scoring, config, seed, job):
    n_iter = max(1, int(config.get("n_iter", 20)))
    total = grid_size(space)
    n_iter = min(n_iter, total)
    if job is not None:
        job.emit("log", f"Random search: {n_iter} of {total:,} combinations")
    return RandomizedSearchCV(
        pipe, space, n_iter=n_iter, cv=cv, scoring=scoring,
        random_state=seed, n_jobs=1, error_score=np.nan, refit=True,
    )


def _bayes_search(pipe, spec, space, cv, scoring, config, X_train, y_train, seed, job, started):  # noqa: N803
    """Bayesian optimisation via scikit-optimize's Gaussian-process surrogate."""
    if not optional.has("skopt"):
        raise TuningError(optional.missing_reason("skopt"))

    from skopt import BayesSearchCV  # type: ignore[import-not-found]
    from skopt.space import Categorical, Integer, Real  # type: ignore[import-not-found]

    dimensions: dict[str, Any] = {}
    for name in space:
        param = spec.param(name)
        if param is None:
            continue
        dimensions[f"model__{name}"] = _to_dimension(param, Real, Integer, Categorical)

    if not dimensions:
        raise TuningError("None of the selected parameters can be optimised numerically.")

    n_iter = max(5, int(config.get("n_iter", 20)))
    if job is not None:
        job.emit("log", f"Bayesian optimisation: {n_iter} evaluations over {len(dimensions)} dimensions")

    searcher = BayesSearchCV(
        pipe,
        dimensions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=seed,
        n_jobs=1,
        error_score=np.nan,
        refit=True,
        optimizer_kwargs={"base_estimator": "GP", "acq_func": config.get("acq_func", "gp_hedge")},
    )

    if job is not None:
        callback = _BayesProgress(job, n_iter)
        searcher.fit(X_train, y_train, callback=callback)
    else:
        searcher.fit(X_train, y_train)

    elapsed = time.perf_counter() - started
    best_params = {k.replace("model__", ""): _plain(v) for k, v in dict(searcher.best_params_).items()}
    summary = {
        "strategy": "bayes",
        "scoring": scoring,
        "best_score": float(searcher.best_score_),
        "best_params": best_params,
        "n_candidates": n_iter,
        "elapsed_seconds": elapsed,
        "acq_func": config.get("acq_func", "gp_hedge"),
        "top_results": _top_results(searcher.cv_results_),
    }
    return searcher.best_estimator_, summary, best_params


def _to_dimension(param: ParamSpec, Real, Integer, Categorical):  # noqa: N803
    if param.kind == "float" and param.low is not None and param.high is not None:
        prior = "log-uniform" if param.log_scale and param.low > 0 else "uniform"
        return Real(float(param.low), float(param.high), prior=prior)
    if param.kind == "int" and param.low is not None and param.high is not None:
        return Integer(int(param.low), int(param.high))
    choices = param.choices or [param.default]
    return Categorical([c for c in choices if c is not None] or [param.default])


class _BayesProgress:
    """skopt callback that streams search progress to the training log."""

    def __init__(self, job: Any, total: int) -> None:
        self.job = job
        self.total = total
        self.count = 0

    def __call__(self, result) -> bool:
        self.count += 1
        best = -float(result.fun)  # skopt minimises the negated score
        self.job.emit(
            "status",
            f"Bayesian search {self.count}/{self.total} - best {best:.4f}",
            fraction=0.1 + 0.2 * self.count / max(1, self.total),
        )
        return bool(getattr(self.job, "cancelled", False))  # returning True stops the search


def _top_results(cv_results: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    scores = np.asarray(cv_results.get("mean_test_score", []), dtype=float)
    if scores.size == 0:
        return []
    order = np.argsort(np.where(np.isfinite(scores), scores, -np.inf))[::-1][:limit]
    stds = np.asarray(cv_results.get("std_test_score", np.zeros_like(scores)), dtype=float)
    params = cv_results.get("params", [])
    return [
        {
            "rank": position + 1,
            "score": float(scores[index]),
            "std": float(stds[index]) if index < len(stds) else 0.0,
            "params": {k.replace("model__", ""): _plain(v) for k, v in dict(params[index]).items()},
        }
        for position, index in enumerate(order)
        if index < len(params)
    ]


def _plain(value: Any) -> Any:
    """Convert numpy scalars from skopt back into plain Python values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def expand_grid(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination in a grid, used for the preview table in the tuning UI."""
    if not space:
        return []
    names = list(space)
    return [dict(zip(names, values)) for values in itertools.product(*(space[n] for n in names))]


def warmstart_suggestion(
    model_key: str, n_rows: int, n_features: int, history: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Suggest hyperparameters from past experiments on similarly shaped data.

    ``history`` rows come from the experiment database. The closest match by
    (log-rows, log-features) distance wins, provided it scored respectably.
    """
    candidates = [
        row
        for row in history
        if row.get("model_key") == model_key and row.get("params") and row.get("best_metric") is not None
    ]
    if not candidates:
        return None

    def distance(row: dict[str, Any]) -> float:
        rows_delta = np.log1p(abs(float(row.get("n_rows", 0)) - n_rows))
        features_delta = np.log1p(abs(float(row.get("n_features", 0)) - n_features))
        return float(rows_delta + features_delta)

    best = min(candidates, key=distance)
    if float(best.get("best_metric", 0)) < 0.3:
        return None
    return {
        "params": best["params"],
        "source": best.get("name", "a previous run"),
        "metric": best.get("best_metric"),
        "n_rows": best.get("n_rows"),
        "similarity": f"{best.get('n_rows', 0):,} rows x {best.get('n_features', 0)} features",
    }
