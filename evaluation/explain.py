"""Model interpretability: importances, permutation, SHAP and partial dependence.

SHAP is optional and can be slow, so every entry point takes a time budget and
falls back to permutation importance when the budget would be blown.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

from evaluation import plots
from utils import optional


class ExplanationError(Exception):
    """Raised with a user-facing message when an explanation cannot be produced."""


def _final_estimator(pipeline: Any) -> Any:
    """The estimator at the end of a pipeline, unwrapping our label-encoder shim.

    Only :class:`LabelEncodedClassifier` is unwrapped -- checking for an
    ``estimator_`` attribute would wrongly unwrap ensembles like RandomForest,
    whose ``estimator_`` is the *unfitted* base-tree prototype.
    """
    from models.wrappers import LabelEncodedClassifier

    estimator = pipeline
    if hasattr(pipeline, "named_steps"):
        estimator = pipeline.named_steps.get("model", list(pipeline.named_steps.values())[-1])
    if isinstance(estimator, LabelEncodedClassifier):
        return getattr(estimator, "estimator_", estimator)
    return estimator


def _transform(pipeline: Any, X) -> np.ndarray:  # noqa: N803
    """Run X through the preprocessing steps only, leaving the estimator out."""
    from preprocessing.pipeline import transform_only

    transformed = transform_only(pipeline, X)
    return transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)


# ------------------------------------------------------------- native importance
def native_importance(run: Any) -> tuple[list[str], np.ndarray] | None:
    """Feature importances or coefficients straight from the fitted estimator."""
    estimator = _final_estimator(run.estimator)
    names = list(run.feature_names)

    values = getattr(estimator, "feature_importances_", None)
    if values is None:
        coefficients = getattr(estimator, "coef_", None)
        if coefficients is None:
            return None
        coefficients = np.asarray(coefficients)
        # Multi-class linear models give one row per class; average the magnitudes.
        values = np.abs(coefficients).mean(axis=0) if coefficients.ndim > 1 else coefficients

    values = np.asarray(values, dtype=float).ravel()
    if len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]
    return names, values


# ------------------------------------------------------------------ permutation
def permutation_scores(
    run: Any, *, n_repeats: int = 10, max_samples: int = 1000, seed: int = 42
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Permutation importance on the test set, with a standard deviation per feature."""
    if run.X_test is None or run.y_test is None:
        raise ExplanationError("This run has no held-out test set to permute.")

    X, y = run.X_test, run.y_test
    if len(X) > max_samples:                      # subsample so the UI stays responsive
        rng = np.random.default_rng(seed)
        index = rng.choice(len(X), max_samples, replace=False)
        X = X.iloc[index] if hasattr(X, "iloc") else X[index]
        y = y.iloc[index] if hasattr(y, "iloc") else np.asarray(y)[index]

    scoring = "f1_weighted" if run.task == "classification" else "r2"
    try:
        result = permutation_importance(
            run.estimator, X, y, n_repeats=n_repeats, random_state=seed, scoring=scoring, n_jobs=1
        )
    except Exception as exc:
        raise ExplanationError(f"Permutation importance failed: {exc}") from exc

    names = list(X.columns) if hasattr(X, "columns") else [f"feature_{i}" for i in range(np.shape(X)[1])]
    return names, result.importances_mean, result.importances_std


# ------------------------------------------------------------------------ SHAP
def shap_values(
    run: Any, *, max_samples: int = 200, time_budget: float = 5.0
) -> dict[str, Any]:
    """Compute SHAP values, preferring the fast TreeExplainer when applicable.

    Returns a dict with ``values``, ``data`` and ``feature_names``.  Raises
    :class:`ExplanationError` when SHAP is missing or the budget is too small.
    """
    if not optional.has("shap"):
        raise ExplanationError(optional.missing_reason("shap"))

    import shap  # type: ignore[import-not-found]

    if run.X_test is None:
        raise ExplanationError("This run has no test set to explain.")

    estimator = _final_estimator(run.estimator)
    transformed = _transform(run.estimator, run.X_test)
    sample_size = min(max_samples, len(transformed))
    if sample_size < 2:
        raise ExplanationError("Not enough test rows to compute SHAP values.")

    rng = np.random.default_rng(run.seed)
    index = rng.choice(len(transformed), sample_size, replace=False)
    sample = transformed[index]

    names = list(run.feature_names)
    if len(names) != sample.shape[1]:
        names = [f"feature_{i}" for i in range(sample.shape[1])]

    started = time.perf_counter()
    is_tree = any(
        token in type(estimator).__name__
        for token in ("Forest", "Tree", "XGB", "LGBM", "CatBoost", "GradientBoosting")
    )

    try:
        if is_tree:
            explainer = shap.TreeExplainer(estimator)
            values = explainer.shap_values(sample, check_additivity=False)
        else:
            # KernelExplainer is O(n_background x n_samples); keep both tiny.
            background = shap.kmeans(sample, min(10, max(2, sample_size // 10)))
            budget_rows = max(5, min(50, int(time_budget * 10)))
            predict = estimator.predict_proba if hasattr(estimator, "predict_proba") else estimator.predict
            explainer = shap.KernelExplainer(predict, background)
            sample = sample[:budget_rows]
            values = explainer.shap_values(sample, nsamples=100, silent=True)
    except Exception as exc:
        raise ExplanationError(f"SHAP failed for this model: {exc}") from exc

    elapsed = time.perf_counter() - started
    array = np.asarray(values)
    # Multi-class explainers return (n_samples, n_features, n_classes); collapse it.
    if array.ndim == 3:
        array = np.abs(array).mean(axis=2)
    elif isinstance(values, list):
        array = np.abs(np.asarray(values)).mean(axis=0)

    return {
        "values": array,
        "data": sample,
        "feature_names": names,
        "elapsed": elapsed,
        "explainer": "TreeExplainer" if is_tree else "KernelExplainer",
    }


def shap_summary_figure(result: dict[str, Any], *, top_n: int = 20, figsize=(6.5, 5.0)):
    """Beeswarm-style summary: SHAP magnitude per feature."""
    values = np.asarray(result["values"], dtype=float)
    data = np.asarray(result["data"], dtype=float)
    names = result["feature_names"]

    mean_absolute = np.abs(values).mean(axis=0)
    order = np.argsort(mean_absolute)[::-1][:top_n][::-1]

    figure = plots.new_figure((figsize[0], max(3.0, 0.3 * len(order) + 1.4)))
    ax = figure.add_subplot(111)

    rng = np.random.default_rng(0)
    for row, feature in enumerate(order):
        shap_column = values[:, feature]
        feature_column = data[:, feature]
        spread = np.ptp(feature_column)
        normalised = (feature_column - feature_column.min()) / spread if spread > 0 else np.full_like(feature_column, 0.5)
        jitter = rng.uniform(-0.16, 0.16, len(shap_column))
        ax.scatter(shap_column, np.full(len(shap_column), row) + jitter, c=normalised,
                   cmap="coolwarm", s=12, alpha=0.75, edgecolors="none")

    ax.axvline(0, color=plots._THEME["muted"], linewidth=1, linestyle="--")
    ax.set_yticks(range(len(order)), [str(names[i])[:26] for i in order], fontsize=8)
    plots._style_axes(ax, title=f"SHAP summary ({result.get('explainer', 'SHAP')})",
                      xlabel="SHAP value (impact on the prediction)")
    return figure


def shap_dependence_figure(result: dict[str, Any], feature_index: int, *, figsize=(6.0, 4.5)):
    """SHAP value vs. feature value for one feature."""
    values = np.asarray(result["values"], dtype=float)
    data = np.asarray(result["data"], dtype=float)
    names = result["feature_names"]
    if feature_index >= values.shape[1]:
        return plots.message_figure("That feature is not present in the SHAP result.", figsize)

    figure = plots.new_figure(figsize)
    ax = figure.add_subplot(111)
    scatter = ax.scatter(data[:, feature_index], values[:, feature_index],
                         c=data[:, feature_index], cmap="coolwarm", s=20, alpha=0.8, edgecolors="none")
    figure.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(
        colors=plots._THEME["muted"], labelsize=8
    )
    ax.axhline(0, color=plots._THEME["muted"], linewidth=1, linestyle="--")
    plots._style_axes(ax, title=f"SHAP dependence - {names[feature_index]}",
                      xlabel=str(names[feature_index]), ylabel="SHAP value")
    return figure


def shap_force_text(result: dict[str, Any], row: int = 0, *, top_n: int = 8) -> list[str]:
    """Textual force plot: the features pushing one prediction up or down."""
    values = np.asarray(result["values"], dtype=float)
    data = np.asarray(result["data"], dtype=float)
    names = result["feature_names"]
    if row >= len(values):
        return ["That row is not in the SHAP sample."]

    contributions = values[row]
    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    lines = [f"Explaining sample #{row}:"]
    for index in order:
        direction = "increases" if contributions[index] > 0 else "decreases"
        lines.append(
            f"  {names[index]} = {data[row, index]:.4g}  ->  {direction} the prediction "
            f"by {abs(contributions[index]):.4g}"
        )
    return lines


# ------------------------------------------------------- partial dependence
def partial_dependence_figure(
    run: Any, features: Sequence[int | str], *, grid_resolution: int = 30, figsize=(6.5, 4.5)
):
    """1-D or 2-D partial dependence for the selected feature(s)."""
    if run.X_train is None:
        raise ExplanationError("This run has no training data for partial dependence.")

    X = run.X_train
    if len(X) > 500:
        X = X.sample(500, random_state=run.seed) if hasattr(X, "sample") else X[:500]

    columns = list(X.columns) if hasattr(X, "columns") else list(range(np.shape(X)[1]))
    resolved: list[int] = []
    for feature in features:
        if isinstance(feature, str):
            if feature not in columns:
                raise ExplanationError(f"'{feature}' is not one of the input columns.")
            resolved.append(columns.index(feature))
        else:
            resolved.append(int(feature))

    target = [tuple(resolved)] if len(resolved) == 2 else [resolved[0]]
    try:
        result = partial_dependence(
            run.estimator, X, target, grid_resolution=grid_resolution, kind="average"
        )
    except Exception as exc:
        raise ExplanationError(f"Partial dependence failed: {exc}") from exc

    average = np.asarray(result["average"])
    grids = result["grid_values"]

    figure = plots.new_figure(figsize)
    ax = figure.add_subplot(111)

    if len(resolved) == 2:
        surface = average[0]
        image = ax.contourf(grids[0], grids[1], surface.T, levels=18, cmap="viridis")
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(
            colors=plots._THEME["muted"], labelsize=8
        )
        plots._style_axes(
            ax,
            title="Partial dependence (2-D)",
            xlabel=str(columns[resolved[0]]),
            ylabel=str(columns[resolved[1]]),
        )
    else:
        line = average[0] if average.ndim > 1 else average
        ax.plot(grids[0], line, color=plots.PALETTE[0], linewidth=2)
        ax.fill_between(grids[0], line.min(), line, color=plots.PALETTE[0], alpha=0.15)
        plots._style_axes(
            ax,
            title=f"Partial dependence - {columns[resolved[0]]}",
            xlabel=str(columns[resolved[0]]),
            ylabel="Average prediction",
        )
    return figure


# ------------------------------------------------------------------ dispatcher
def best_available_importance(run: Any, *, prefer: str = "auto", time_budget: float = 5.0) -> dict[str, Any]:
    """Pick the best importance method this run supports and return a figure.

    ``prefer`` is one of ``auto``, ``native``, ``permutation`` or ``shap``.
    """
    if prefer in {"auto", "shap"} and optional.has("shap"):
        try:
            result = shap_values(run, time_budget=time_budget)
            if prefer == "shap" or result["elapsed"] <= time_budget:
                return {
                    "method": "shap",
                    "figure": shap_summary_figure(result),
                    "result": result,
                    "note": f"SHAP via {result['explainer']} in {result['elapsed']:.1f}s",
                }
        except ExplanationError as exc:
            if prefer == "shap":
                raise
            last_error = str(exc)
        else:
            last_error = ""
    else:
        last_error = "" if optional.has("shap") else optional.missing_reason("shap")

    if prefer in {"auto", "native"}:
        native = native_importance(run)
        if native is not None:
            names, values = native
            return {
                "method": "native",
                "figure": plots.feature_importance(names, values, title="Feature importance (model native)"),
                "note": "Impurity-based or coefficient magnitude from the fitted model",
            }

    names, means, stds = permutation_scores(run)
    return {
        "method": "permutation",
        "figure": plots.feature_importance(
            names, means, errors=stds, title="Permutation importance (test set)"
        ),
        "note": "Permutation importance with standard deviation over 10 shuffles"
        + (f". {last_error}" if last_error else ""),
    }


def feature_selection_ranking(run: Any, *, top_n: int = 20) -> pd.DataFrame:
    """Table of the most influential features, for the report and the UI."""
    native = native_importance(run)
    if native is not None:
        names, values = native
        method = "model native"
    else:
        names, values, _ = permutation_scores(run)
        method = "permutation"

    frame = pd.DataFrame({"feature": [str(n) for n in names], "importance": np.asarray(values, dtype=float)})
    frame["abs"] = frame["importance"].abs()
    frame = frame.sort_values("abs", ascending=False).head(top_n).drop(columns="abs")
    frame.insert(0, "rank", range(1, len(frame) + 1))
    frame["method"] = method
    return frame.reset_index(drop=True)
