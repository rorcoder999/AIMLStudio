"""Matplotlib figure builders.

Every function returns a ``Figure`` that the UI embeds with
``FigureCanvasTkAgg``.  Colours come from :func:`apply_theme` so the charts match
the CustomTkinter light/dark theme.
"""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # the Tk canvas attaches its own backend per-figure

import numpy as np
from matplotlib.figure import Figure
from sklearn import metrics as sk

PALETTE = [
    "#4C8BF5", "#F5A623", "#50C878", "#E4572E", "#9B59B6",
    "#17A2B8", "#E91E63", "#8BC34A", "#FF7043", "#607D8B",
]

_THEME = {
    "background": "#242424",
    "surface": "#2B2B2B",
    "text": "#E8E8E8",
    "grid": "#3F3F3F",
    "muted": "#9A9A9A",
}


def apply_theme(mode: str) -> None:
    """Switch the chart palette between the light and dark UI themes."""
    global _THEME
    if mode == "light":
        _THEME = {
            "background": "#F5F5F5",
            "surface": "#FFFFFF",
            "text": "#1A1A1A",
            "grid": "#DCDCDC",
            "muted": "#6B6B6B",
        }
    else:
        _THEME = {
            "background": "#242424",
            "surface": "#2B2B2B",
            "text": "#E8E8E8",
            "grid": "#3F3F3F",
            "muted": "#9A9A9A",
        }


def new_figure(figsize: tuple[float, float] = (6.0, 4.0), dpi: int = 100) -> Figure:
    figure = Figure(figsize=figsize, dpi=dpi, facecolor=_THEME["background"])
    figure.set_layout_engine("constrained")
    return figure


def _style_axes(ax: Any, *, title: str = "", xlabel: str = "", ylabel: str = "", legend: bool = False) -> None:
    ax.set_facecolor(_THEME["surface"])
    if title:
        ax.set_title(title, color=_THEME["text"], fontsize=11, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color=_THEME["text"], fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=_THEME["text"], fontsize=9)
    ax.tick_params(colors=_THEME["muted"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(_THEME["grid"])
    ax.grid(True, color=_THEME["grid"], linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    if legend:
        frame = ax.legend(fontsize=8, facecolor=_THEME["surface"], edgecolor=_THEME["grid"])
        for text in frame.get_texts():
            text.set_color(_THEME["text"])


def message_figure(text: str, figsize: tuple[float, float] = (6.0, 4.0)) -> Figure:
    """A placeholder chart explaining why a plot is unavailable."""
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.set_facecolor(_THEME["background"])
    ax.text(0.5, 0.5, text, ha="center", va="center", color=_THEME["muted"],
            fontsize=10, wrap=True, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return figure


# ------------------------------------------------------------------ training
def training_curve(history: dict[str, Sequence[float]], figsize=(6.0, 4.0)) -> Figure:
    """Loss and metric curves recorded per epoch."""
    losses = {k: v for k, v in history.items() if "loss" in k.lower() and len(v)}
    others = {
        k: v for k, v in history.items()
        if k not in losses and not k.startswith("lc_") and len(v) and k != "lr"
    }
    if not losses and not others:
        return message_figure("No epoch history.\nTrain a neural network to see live curves.", figsize)

    figure = new_figure(figsize)
    if losses and others:
        ax_loss, ax_metric = figure.subplots(2, 1, sharex=True)
    else:
        ax_loss = figure.add_subplot(111)
        ax_metric = ax_loss

    for index, (name, values) in enumerate(losses.items()):
        ax_loss.plot(range(1, len(values) + 1), values, label=name,
                     color=PALETTE[index % len(PALETTE)], linewidth=1.8)
    if losses:
        _style_axes(ax_loss, title="Training loss", ylabel="Loss",
                    xlabel="" if others else "Epoch", legend=True)

    if others:
        for index, (name, values) in enumerate(others.items()):
            ax_metric.plot(range(1, len(values) + 1), values, label=name,
                           color=PALETTE[(index + len(losses)) % len(PALETTE)], linewidth=1.8)
        _style_axes(ax_metric, title="" if losses else "Training metric",
                    xlabel="Epoch", ylabel="Metric", legend=True)
    return figure


def learning_curve(history: dict[str, Sequence[float]], figsize=(6.0, 4.0)) -> Figure:
    """Train vs. validation score as the training set grows."""
    sizes = history.get("lc_sizes")
    train = history.get("lc_train")
    validation = history.get("lc_validation")
    if not sizes or not train:
        return message_figure(
            "No learning curve recorded.\nEnable 'Compute learning curve' on the Train page.", figsize
        )

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.plot(sizes, train, "o-", color=PALETTE[0], label="Training score", linewidth=1.8)
    if validation:
        ax.plot(sizes, validation, "o-", color=PALETTE[1], label="Validation score", linewidth=1.8)
        ax.fill_between(sizes, train, validation, color=PALETTE[1], alpha=0.12)
        gap = float(np.mean(np.asarray(train) - np.asarray(validation)))
        note = "Large gap: the model is overfitting." if gap > 0.15 else "Train and validation track closely."
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=8, color=_THEME["muted"])
    _style_axes(ax, title="Learning curve", xlabel="Training samples", ylabel="Score", legend=True)
    return figure


# ------------------------------------------------------------ classification
def confusion_matrix(
    matrix: np.ndarray, classes: Sequence[Any], *, normalize: bool = False, figsize=(6.0, 5.0)
) -> Figure:
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)

    display = matrix.astype(float)
    if normalize:
        totals = display.sum(axis=1, keepdims=True)
        display = np.divide(display, totals, out=np.zeros_like(display), where=totals > 0)

    image = ax.imshow(display, cmap="Blues", interpolation="nearest", aspect="auto")
    colorbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(colors=_THEME["muted"], labelsize=8)
    colorbar.outline.set_edgecolor(_THEME["grid"])

    labels = [str(c) for c in classes]
    ax.set_xticks(range(len(labels)), labels, rotation=45 if max(map(len, labels)) > 6 else 0,
                  ha="right" if max(map(len, labels)) > 6 else "center")
    ax.set_yticks(range(len(labels)), labels)

    # Annotate each cell, flipping the text colour on dark tiles.
    threshold = display.max() / 2 if display.size else 0.5
    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            value = display[row, column]
            text = f"{value:.2f}" if normalize else f"{int(matrix[row, column]):,}"
            ax.text(column, row, text, ha="center", va="center", fontsize=9,
                    color="white" if value > threshold else "#1A1A1A")

    _style_axes(ax, title="Confusion matrix" + (" (row-normalised)" if normalize else ""),
                xlabel="Predicted", ylabel="Actual")
    ax.grid(False)
    return figure


def roc_curves(
    y_true: Any, y_proba: Any, classes: Sequence[Any], *, figsize=(6.0, 4.5)
) -> Figure:
    true = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba, dtype=float)
    if proba.ndim != 2 or len(classes) < 2:
        return message_figure("ROC needs class probabilities.\nPick a model that supports predict_proba.", figsize)

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)

    if len(classes) == 2 and proba.shape[1] == 2:
        fpr, tpr, _ = sk.roc_curve(true, proba[:, 1], pos_label=classes[1])
        ax.plot(fpr, tpr, color=PALETTE[0], linewidth=2,
                label=f"AUC = {sk.auc(fpr, tpr):.4f}")
    else:
        for index, label in enumerate(classes):
            if index >= proba.shape[1]:
                break
            binary = (true == label).astype(int)
            if binary.sum() in (0, len(binary)):
                continue
            fpr, tpr, _ = sk.roc_curve(binary, proba[:, index])
            ax.plot(fpr, tpr, color=PALETTE[index % len(PALETTE)], linewidth=1.6,
                    label=f"{label} (AUC {sk.auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "--", color=_THEME["muted"], linewidth=1, label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style_axes(ax, title="ROC curve", xlabel="False positive rate",
                ylabel="True positive rate", legend=True)
    return figure


def precision_recall_curves(
    y_true: Any, y_proba: Any, classes: Sequence[Any], *, figsize=(6.0, 4.5)
) -> Figure:
    true = np.asarray(y_true).ravel()
    proba = np.asarray(y_proba, dtype=float)
    if proba.ndim != 2 or len(classes) < 2:
        return message_figure("Precision-recall needs class probabilities.", figsize)

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)

    if len(classes) == 2 and proba.shape[1] == 2:
        binary = (true == classes[1]).astype(int)
        precision, recall, _ = sk.precision_recall_curve(binary, proba[:, 1])
        average = sk.average_precision_score(binary, proba[:, 1])
        ax.plot(recall, precision, color=PALETTE[0], linewidth=2, label=f"AP = {average:.4f}")
        ax.axhline(binary.mean(), linestyle="--", color=_THEME["muted"], linewidth=1,
                   label=f"Baseline = {binary.mean():.3f}")
    else:
        for index, label in enumerate(classes):
            if index >= proba.shape[1]:
                break
            binary = (true == label).astype(int)
            if binary.sum() == 0:
                continue
            precision, recall, _ = sk.precision_recall_curve(binary, proba[:, index])
            average = sk.average_precision_score(binary, proba[:, index])
            ax.plot(recall, precision, color=PALETTE[index % len(PALETTE)], linewidth=1.6,
                    label=f"{label} (AP {average:.3f})")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style_axes(ax, title="Precision-recall curve", xlabel="Recall", ylabel="Precision", legend=True)
    return figure


def calibration_plot(y_true: Any, y_proba: Any, classes: Sequence[Any], *, bins: int = 10, figsize=(6.0, 4.5)) -> Figure:
    """Predicted probability vs. observed frequency."""
    proba = np.asarray(y_proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] < 2:
        return message_figure("Calibration needs class probabilities.", figsize)

    true = np.asarray(y_true).ravel()
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.plot([0, 1], [0, 1], "--", color=_THEME["muted"], linewidth=1, label="Perfectly calibrated")

    targets = [1] if len(classes) == 2 else range(min(len(classes), proba.shape[1]))
    for index in targets:
        binary = (true == classes[index]).astype(int)
        scores = proba[:, index]
        edges = np.linspace(0, 1, bins + 1)
        assignments = np.clip(np.digitize(scores, edges[1:-1]), 0, bins - 1)
        xs, ys = [], []
        for bucket in range(bins):
            mask = assignments == bucket
            if mask.sum() >= 3:
                xs.append(float(scores[mask].mean()))
                ys.append(float(binary[mask].mean()))
        if xs:
            ax.plot(xs, ys, "o-", color=PALETTE[index % len(PALETTE)], linewidth=1.8,
                    label=f"{classes[index]}")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style_axes(ax, title="Calibration", xlabel="Mean predicted probability",
                ylabel="Observed frequency", legend=True)
    return figure


def threshold_plot(sweep: dict[str, np.ndarray], *, best: float | None = None, figsize=(6.0, 4.5)) -> Figure:
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    thresholds = sweep["thresholds"]
    for index, key in enumerate(("precision", "recall", "f1", "accuracy")):
        if key in sweep:
            ax.plot(thresholds, sweep[key], color=PALETTE[index], linewidth=1.8, label=key.capitalize())
    if best is not None:
        ax.axvline(best, linestyle="--", color=PALETTE[4], linewidth=1.5, label=f"Best = {best:.2f}")
    ax.set_xlim(0, 1)
    _style_axes(ax, title="Metric vs. decision threshold", xlabel="Threshold", ylabel="Score", legend=True)
    return figure


# ---------------------------------------------------------------- regression
def residual_plot(y_true: Any, y_pred: Any, *, figsize=(6.0, 4.5)) -> Figure:
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    residuals = true - pred

    figure = new_figure(figsize)
    ax_scatter, ax_hist = figure.subplots(1, 2, width_ratios=[2.2, 1])

    ax_scatter.scatter(pred, residuals, s=16, alpha=0.6, color=PALETTE[0], edgecolors="none")
    ax_scatter.axhline(0, color=PALETTE[3], linewidth=1.4, linestyle="--")
    _style_axes(ax_scatter, title="Residuals vs. fitted", xlabel="Predicted", ylabel="Residual")

    ax_hist.hist(residuals, bins=30, orientation="horizontal", color=PALETTE[0], alpha=0.75)
    _style_axes(ax_hist, title="Distribution", xlabel="Count")
    return figure


def qq_plot(y_true: Any, y_pred: Any, *, figsize=(5.5, 4.5)) -> Figure:
    """Normal Q-Q plot of the residuals."""
    from scipy import stats

    residuals = np.asarray(y_true, dtype=float).ravel() - np.asarray(y_pred, dtype=float).ravel()
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 3:
        return message_figure("Not enough residuals for a Q-Q plot.", figsize)

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    (theoretical, ordered), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax.scatter(theoretical, ordered, s=16, alpha=0.7, color=PALETTE[0], edgecolors="none")
    ax.plot(theoretical, slope * theoretical + intercept, color=PALETTE[3], linewidth=1.6)
    ax.text(0.03, 0.94, f"R = {r:.4f}", transform=ax.transAxes, fontsize=9, color=_THEME["muted"])
    _style_axes(ax, title="Normal Q-Q plot of residuals",
                xlabel="Theoretical quantiles", ylabel="Sample quantiles")
    return figure


def prediction_scatter(y_true: Any, y_pred: Any, *, figsize=(5.5, 4.5)) -> Figure:
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.scatter(true, pred, s=18, alpha=0.6, color=PALETTE[0], edgecolors="none")

    low = float(min(true.min(), pred.min()))
    high = float(max(true.max(), pred.max()))
    ax.plot([low, high], [low, high], "--", color=PALETTE[3], linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    _style_axes(ax, title="Actual vs. predicted", xlabel="Actual", ylabel="Predicted", legend=True)
    return figure


# ------------------------------------------------------------------ generic
def feature_importance(
    names: Sequence[str], values: Sequence[float], *, top_n: int = 20,
    errors: Sequence[float] | None = None, title: str = "Feature importance", figsize=(6.0, 5.0)
) -> Figure:
    importances = np.asarray(values, dtype=float)
    if importances.size == 0:
        return message_figure("This model does not expose feature importances.", figsize)

    order = np.argsort(np.abs(importances))[::-1][:top_n][::-1]
    labels = [str(names[i]) if i < len(names) else f"f{i}" for i in order]
    heights = importances[order]

    figure = new_figure((figsize[0], max(3.0, 0.28 * len(order) + 1.2)))
    ax = figure.add_subplot(111)
    colors = [PALETTE[0] if v >= 0 else PALETTE[3] for v in heights]
    bar_errors = np.asarray(errors, dtype=float)[order] if errors is not None else None
    ax.barh(range(len(order)), heights, color=colors, xerr=bar_errors,
            error_kw={"ecolor": _THEME["muted"], "elinewidth": 1})
    ax.set_yticks(range(len(order)), labels, fontsize=8)
    _style_axes(ax, title=title, xlabel="Importance")
    return figure


def class_distribution(distribution: dict[str, int], *, figsize=(5.5, 3.5)) -> Figure:
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    labels = list(distribution)
    counts = [distribution[k] for k in labels]
    bars = ax.bar(range(len(labels)), counts, color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))])
    ax.set_xticks(range(len(labels)), labels, rotation=30 if max(map(len, labels), default=0) > 6 else 0,
                  ha="right" if max(map(len, labels), default=0) > 6 else "center", fontsize=8)
    total = sum(counts) or 1
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{count:,}\n{100 * count / total:.1f}%", ha="center", va="bottom",
                fontsize=8, color=_THEME["text"])
    ax.set_ylim(0, max(counts) * 1.22)
    _style_axes(ax, title="Class distribution", ylabel="Count")
    return figure


def distribution_plot(values: Any, name: str, *, bins: int = 30, figsize=(5.5, 3.5)) -> Figure:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return message_figure(f"No numeric values in '{name}'.", figsize)

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.hist(data, bins=bins, color=PALETTE[0], alpha=0.8)
    ax.axvline(float(data.mean()), color=PALETTE[3], linewidth=1.5, linestyle="--",
               label=f"mean {data.mean():.3g}")
    ax.axvline(float(np.median(data)), color=PALETTE[2], linewidth=1.5, linestyle=":",
               label=f"median {np.median(data):.3g}")
    _style_axes(ax, title=f"Distribution of {name}", xlabel=name, ylabel="Count", legend=True)
    return figure


def correlation_heatmap(matrix: Any, *, figsize=(6.5, 5.5), max_features: int = 30) -> Figure:
    import pandas as pd

    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        return message_figure("Need at least two numeric columns for a correlation matrix.", figsize)
    if matrix.shape[0] > max_features:
        # Keep the most variable features so the labels stay readable.
        keep = matrix.var().sort_values(ascending=False).head(max_features).index
        matrix = matrix.loc[keep, keep]

    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    colorbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(colors=_THEME["muted"], labelsize=8)

    labels = [str(c)[:14] for c in matrix.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    if len(labels) <= 14:
        for row in range(len(labels)):
            for column in range(len(labels)):
                ax.text(column, row, f"{matrix.iat[row, column]:.2f}", ha="center", va="center",
                        fontsize=6.5, color="#1A1A1A" if abs(matrix.iat[row, column]) < 0.6 else "white")

    _style_axes(ax, title="Feature correlation")
    ax.grid(False)
    return figure


def missing_values_plot(summary: Any, *, figsize=(6.0, 4.0)) -> Figure:
    if summary is None or len(summary) == 0:
        return message_figure("No missing values in this dataset.", figsize)

    figure = new_figure((figsize[0], max(3.0, 0.3 * len(summary) + 1.2)))
    ax = figure.add_subplot(111)
    labels = [str(c)[:24] for c in summary["column"]]
    ax.barh(range(len(labels)), summary["percent"], color=PALETTE[1])
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    _style_axes(ax, title="Missing values", xlabel="% missing")
    return figure


def cluster_scatter(
    points: Any, labels: Any, *, title: str = "Clusters", figsize=(6.0, 5.0)
) -> Figure:
    """2-D scatter of cluster assignments, projected with PCA when necessary."""
    data = np.asarray(points, dtype=float)
    if data.ndim != 2 or data.shape[0] == 0:
        return message_figure("No clustering result to display.", figsize)

    if data.shape[1] > 2:
        from sklearn.decomposition import PCA

        data = PCA(n_components=2, random_state=42).fit_transform(data)
        title += " (PCA projection)"
    elif data.shape[1] == 1:
        data = np.column_stack([data[:, 0], np.zeros(len(data))])

    assignments = np.asarray(labels).ravel()
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)

    for index, label in enumerate(np.unique(assignments)):
        mask = assignments == label
        is_noise = label < 0
        ax.scatter(
            data[mask, 0], data[mask, 1], s=22,
            color="#777777" if is_noise else PALETTE[index % len(PALETTE)],
            alpha=0.35 if is_noise else 0.75, edgecolors="none",
            label="noise" if is_noise else f"cluster {label}",
        )
    _style_axes(ax, title=title, xlabel="Component 1", ylabel="Component 2",
                legend=len(np.unique(assignments)) <= 12)
    return figure


def metric_comparison(
    names: Sequence[str], values: Sequence[float], metric_name: str, *, figsize=(6.5, 4.0)
) -> Figure:
    figure = new_figure((figsize[0], max(3.0, 0.4 * len(names) + 1.5)))
    ax = figure.add_subplot(111)
    scores = np.asarray(values, dtype=float)
    order = np.argsort(np.where(np.isfinite(scores), scores, -np.inf))

    ax.barh(range(len(order)), scores[order], color=[PALETTE[i % len(PALETTE)] for i in range(len(order))])
    ax.set_yticks(range(len(order)), [str(names[i])[:28] for i in order], fontsize=8)
    for position, index in enumerate(order):
        if np.isfinite(scores[index]):
            ax.text(scores[index], position, f"  {scores[index]:.4f}", va="center",
                    fontsize=8, color=_THEME["text"])
    _style_axes(ax, title=f"Model comparison - {metric_name}", xlabel=metric_name)
    return figure


def overlay_roc(runs: Sequence[Any], *, figsize=(6.0, 4.5)) -> Figure:
    """Overlay the ROC curves of several runs for side-by-side comparison."""
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    plotted = 0

    for index, run in enumerate(runs):
        if run.y_proba is None or run.y_test is None:
            continue
        proba = np.asarray(run.y_proba, dtype=float)
        classes = list(run.class_labels) or list(np.unique(run.y_test))
        if proba.ndim != 2 or len(classes) != 2 or proba.shape[1] != 2:
            continue
        fpr, tpr, _ = sk.roc_curve(np.asarray(run.y_test).ravel(), proba[:, 1], pos_label=classes[1])
        ax.plot(fpr, tpr, color=PALETTE[index % len(PALETTE)], linewidth=1.8,
                label=f"{run.name} (AUC {sk.auc(fpr, tpr):.3f})")
        plotted += 1

    if plotted == 0:
        return message_figure(
            "No comparable ROC curves.\nOverlay needs binary classification runs with probabilities.", figsize
        )
    ax.plot([0, 1], [0, 1], "--", color=_THEME["muted"], linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style_axes(ax, title="ROC comparison", xlabel="False positive rate",
                ylabel="True positive rate", legend=True)
    return figure


def timeseries_plot(
    actual: Any, predicted: Any = None, *, timestamps: Any = None, title: str = "Forecast", figsize=(7.0, 4.0)
) -> Figure:
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    truth = np.asarray(actual, dtype=float).ravel()
    x = np.asarray(timestamps) if timestamps is not None else np.arange(len(truth))

    ax.plot(x, truth, color=PALETTE[0], linewidth=1.6, label="Actual")
    if predicted is not None:
        forecast = np.asarray(predicted, dtype=float).ravel()
        ax.plot(x[: len(forecast)], forecast, color=PALETTE[3], linewidth=1.6,
                linestyle="--", label="Predicted")
    _style_axes(ax, title=title, xlabel="Time", ylabel="Value", legend=True)
    if timestamps is not None:
        figure.autofmt_xdate(rotation=30)
    return figure


def decomposition_plot(parts: dict[str, np.ndarray], *, figsize=(7.0, 6.0)) -> Figure:
    keys = [k for k in ("observed", "trend", "seasonal", "residual") if k in parts]
    figure = new_figure(figsize)
    axes = figure.subplots(len(keys), 1, sharex=True)
    if len(keys) == 1:
        axes = [axes]
    for index, (ax, key) in enumerate(zip(axes, keys)):
        ax.plot(parts[key], color=PALETTE[index % len(PALETTE)], linewidth=1.3)
        _style_axes(ax, title=key.capitalize() if index == 0 else "", ylabel=key.capitalize())
    axes[-1].set_xlabel("Time step", color=_THEME["text"], fontsize=9)
    return figure


def image_grid(images: np.ndarray, titles: Sequence[str] | None = None, *, columns: int = 4, figsize=(6.0, 5.0)) -> Figure:
    """Thumbnail grid used by the image data preview and prediction pane."""
    count = len(images)
    if count == 0:
        return message_figure("No images to preview.", figsize)
    rows = int(np.ceil(count / columns))

    figure = new_figure(figsize)
    axes = figure.subplots(rows, columns, squeeze=False)
    for index in range(rows * columns):
        ax = axes[index // columns][index % columns]
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(_THEME["grid"])
        if index < count:
            image = images[index]
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1)
            if titles and index < len(titles):
                ax.set_title(str(titles[index]), fontsize=8, color=_THEME["text"])
        else:
            ax.set_facecolor(_THEME["background"])
    return figure


def elbow_plot(k_values: Sequence[int], inertias: Sequence[float], silhouettes: Sequence[float] | None = None,
               *, figsize=(6.0, 4.0)) -> Figure:
    """Inertia and silhouette vs. k, to help choose the number of clusters."""
    figure = new_figure(figsize)
    ax = figure.add_subplot(111)
    ax.plot(k_values, inertias, "o-", color=PALETTE[0], linewidth=1.8, label="Inertia")
    _style_axes(ax, title="Choosing k", xlabel="Clusters (k)", ylabel="Inertia")

    if silhouettes:
        twin = ax.twinx()
        twin.plot(k_values, silhouettes, "s--", color=PALETTE[1], linewidth=1.6, label="Silhouette")
        twin.set_ylabel("Silhouette", color=_THEME["text"], fontsize=9)
        twin.tick_params(colors=_THEME["muted"], labelsize=8)
        best = int(np.argmax(silhouettes))
        twin.axvline(k_values[best], linestyle=":", color=PALETTE[2], linewidth=1.4)
        twin.text(k_values[best], max(silhouettes), f" best k = {k_values[best]}",
                  fontsize=8, color=_THEME["text"], va="top")
    return figure
