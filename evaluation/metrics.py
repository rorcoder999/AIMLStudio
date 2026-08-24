"""Metric computation for regression, classification and clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as sk

# (key, display label, higher_is_better, format spec)
REGRESSION_METRICS = [
    ("r2", "R2", True, ".4f"),
    ("adjusted_r2", "Adjusted R2", True, ".4f"),
    ("rmse", "RMSE", False, ".4f"),
    ("mse", "MSE", False, ".4f"),
    ("mae", "MAE", False, ".4f"),
    ("mape", "MAPE (%)", False, ".2f"),
    ("explained_variance", "Explained variance", True, ".4f"),
    ("max_error", "Max error", False, ".4f"),
    ("median_absolute_error", "Median abs. error", False, ".4f"),
]

CLASSIFICATION_METRICS = [
    ("accuracy", "Accuracy", True, ".4f"),
    ("balanced_accuracy", "Balanced accuracy", True, ".4f"),
    ("precision", "Precision (weighted)", True, ".4f"),
    ("recall", "Recall (weighted)", True, ".4f"),
    ("f1", "F1 (weighted)", True, ".4f"),
    ("f1_macro", "F1 (macro)", True, ".4f"),
    ("f1_micro", "F1 (micro)", True, ".4f"),
    ("roc_auc", "ROC-AUC", True, ".4f"),
    ("pr_auc", "PR-AUC", True, ".4f"),
    ("cohen_kappa", "Cohen's kappa", True, ".4f"),
    ("mcc", "Matthews corr.", True, ".4f"),
    ("log_loss", "Log loss", False, ".4f"),
]

CLUSTERING_METRICS = [
    ("silhouette", "Silhouette", True, ".4f"),
    ("davies_bouldin", "Davies-Bouldin", False, ".4f"),
    ("calinski_harabasz", "Calinski-Harabasz", True, ".1f"),
    ("n_clusters", "Clusters found", True, ".0f"),
    ("noise_points", "Noise points", False, ".0f"),
]

LOWER_IS_BETTER = {
    key for group in (REGRESSION_METRICS, CLASSIFICATION_METRICS, CLUSTERING_METRICS)
    for key, _, higher, _ in group
    if not higher
}


def metric_catalogue(task: str) -> list[tuple[str, str, bool, str]]:
    return {
        "regression": REGRESSION_METRICS,
        "classification": CLASSIFICATION_METRICS,
        "clustering": CLUSTERING_METRICS,
    }.get(task, [])


def metric_label(key: str) -> str:
    for group in (REGRESSION_METRICS, CLASSIFICATION_METRICS, CLUSTERING_METRICS):
        for candidate, label, _, _ in group:
            if candidate == key:
                return label
    return key


def format_metric(key: str, value: float) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    for group in (REGRESSION_METRICS, CLASSIFICATION_METRICS, CLUSTERING_METRICS):
        for candidate, _, _, spec in group:
            if candidate == key:
                return format(value, spec)
    return f"{value:.4f}"


# ----------------------------------------------------------------- regression
def regression_metrics(
    y_true: Any, y_pred: Any, *, n_features: int | None = None
) -> dict[str, float]:
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[mask], pred[mask]
    if len(true) == 0:
        return {}

    mse = float(sk.mean_squared_error(true, pred))
    r2 = float(sk.r2_score(true, pred))
    results = {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(sk.mean_absolute_error(true, pred)),
        "r2": r2,
        "explained_variance": float(sk.explained_variance_score(true, pred)),
        "max_error": float(sk.max_error(true, pred)),
        "median_absolute_error": float(sk.median_absolute_error(true, pred)),
    }

    # MAPE is undefined at zero, so only average over non-zero actuals.
    nonzero = np.abs(true) > 1e-9
    results["mape"] = (
        float(np.mean(np.abs((true[nonzero] - pred[nonzero]) / true[nonzero])) * 100.0)
        if nonzero.any()
        else float("nan")
    )

    if n_features and len(true) > n_features + 1:
        results["adjusted_r2"] = float(
            1 - (1 - r2) * (len(true) - 1) / (len(true) - n_features - 1)
        )
    else:
        results["adjusted_r2"] = float("nan")
    return results


# ------------------------------------------------------------- classification
def classification_metrics(
    y_true: Any, y_pred: Any, y_proba: Any = None, *, labels: Any = None
) -> dict[str, float]:
    true = np.asarray(y_true).ravel()
    pred = np.asarray(y_pred).ravel()
    if len(true) == 0:
        return {}

    classes = np.unique(np.concatenate([true, pred])) if labels is None else np.asarray(labels)
    binary = len(classes) == 2

    results = {
        "accuracy": float(sk.accuracy_score(true, pred)),
        "balanced_accuracy": float(sk.balanced_accuracy_score(true, pred)),
        "precision": float(sk.precision_score(true, pred, average="weighted", zero_division=0)),
        "recall": float(sk.recall_score(true, pred, average="weighted", zero_division=0)),
        "f1": float(sk.f1_score(true, pred, average="weighted", zero_division=0)),
        "f1_macro": float(sk.f1_score(true, pred, average="macro", zero_division=0)),
        "f1_micro": float(sk.f1_score(true, pred, average="micro", zero_division=0)),
        "cohen_kappa": float(sk.cohen_kappa_score(true, pred)),
        "mcc": float(sk.matthews_corrcoef(true, pred)),
    }

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        try:
            if binary and proba.ndim == 2 and proba.shape[1] == 2:
                positive = proba[:, 1]
                results["roc_auc"] = float(sk.roc_auc_score(true, positive))
                results["pr_auc"] = float(sk.average_precision_score(
                    (true == classes[1]).astype(int), positive
                ))
            elif proba.ndim == 2 and proba.shape[1] == len(classes):
                results["roc_auc"] = float(
                    sk.roc_auc_score(true, proba, multi_class="ovr", average="weighted", labels=classes)
                )
                results["pr_auc"] = float(
                    sk.average_precision_score(_one_hot(true, classes), proba, average="weighted")
                )
        except (ValueError, IndexError):
            pass  # a fold with a single class present - AUC is undefined

        try:
            results["log_loss"] = float(sk.log_loss(true, proba, labels=classes))
        except (ValueError, IndexError):
            pass

    return results


def per_class_report(y_true: Any, y_pred: Any, *, labels: Any = None) -> list[dict[str, Any]]:
    """Per-class precision/recall/F1/support rows for the metrics table."""
    true, pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([true, pred])) if labels is None else np.asarray(labels)

    precision, recall, f1, support = sk.precision_recall_fscore_support(
        true, pred, labels=classes, zero_division=0
    )
    rows = [
        {
            "Class": str(label),
            "Precision": f"{p:.4f}",
            "Recall": f"{r:.4f}",
            "F1": f"{f:.4f}",
            "Support": int(s),
        }
        for label, p, r, f, s in zip(classes, precision, recall, f1, support)
    ]

    for average in ("macro", "weighted"):
        p, r, f, _ = sk.precision_recall_fscore_support(
            true, pred, average=average, zero_division=0
        )
        rows.append(
            {
                "Class": f"-- {average} avg --",
                "Precision": f"{p:.4f}",
                "Recall": f"{r:.4f}",
                "F1": f"{f:.4f}",
                "Support": int(len(true)),
            }
        )
    return rows


def confusion(y_true: Any, y_pred: Any, *, labels: Any = None, normalize: str | None = None):
    true, pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([true, pred])) if labels is None else np.asarray(labels)
    matrix = sk.confusion_matrix(true, pred, labels=classes, normalize=normalize)
    return matrix, classes


# ----------------------------------------------------------------- clustering
def clustering_metrics(X: Any, labels: Any) -> dict[str, float]:  # noqa: N803
    features = np.asarray(X, dtype=float)
    assignments = np.asarray(labels).ravel()
    unique = np.unique(assignments)
    real = unique[unique >= 0]                     # DBSCAN marks noise as -1

    results = {
        "n_clusters": float(len(real)),
        "noise_points": float(int((assignments < 0).sum())),
    }
    if len(real) < 2:
        return results

    mask = assignments >= 0
    subset_X, subset_labels = features[mask], assignments[mask]
    if len(np.unique(subset_labels)) < 2 or len(subset_X) < 3:
        return results

    try:
        results["silhouette"] = float(sk.silhouette_score(subset_X, subset_labels))
        results["davies_bouldin"] = float(sk.davies_bouldin_score(subset_X, subset_labels))
        results["calinski_harabasz"] = float(sk.calinski_harabasz_score(subset_X, subset_labels))
    except ValueError:
        pass
    return results


# -------------------------------------------------------------------- helpers
def compute_metrics(
    task: str,
    y_true: Any = None,
    y_pred: Any = None,
    *,
    y_proba: Any = None,
    X: Any = None,  # noqa: N803
    n_features: int | None = None,
    labels: Any = None,
) -> dict[str, float]:
    """Dispatch to the right metric family for ``task``."""
    if task == "regression":
        return regression_metrics(y_true, y_pred, n_features=n_features)
    if task == "classification":
        return classification_metrics(y_true, y_pred, y_proba, labels=labels)
    if task == "clustering":
        return clustering_metrics(X, y_pred)
    return {}


def score_predictions(y_true: Any, y_pred: Any, *, task: str, metric: str) -> float:
    """Single metric value, always oriented so that higher is better."""
    values = compute_metrics(task, y_true, y_pred)
    value = values.get(metric, float("nan"))
    return -value if metric in LOWER_IS_BETTER and np.isfinite(value) else value


def threshold_sweep(
    y_true: Any, y_score: Any, *, positive_label: Any = 1, steps: int = 101
) -> dict[str, np.ndarray]:
    """Precision/recall/F1/accuracy across every decision threshold."""
    true = (np.asarray(y_true).ravel() == positive_label).astype(int)
    scores = np.asarray(y_score, dtype=float).ravel()
    thresholds = np.linspace(0.0, 1.0, steps)

    precision, recall, f1, accuracy = [], [], [], []
    for threshold in thresholds:
        predicted = (scores >= threshold).astype(int)
        precision.append(sk.precision_score(true, predicted, zero_division=0))
        recall.append(sk.recall_score(true, predicted, zero_division=0))
        f1.append(sk.f1_score(true, predicted, zero_division=0))
        accuracy.append(sk.accuracy_score(true, predicted))

    return {
        "thresholds": thresholds,
        "precision": np.asarray(precision),
        "recall": np.asarray(recall),
        "f1": np.asarray(f1),
        "accuracy": np.asarray(accuracy),
    }


def best_threshold(sweep: dict[str, np.ndarray], objective: str = "f1") -> tuple[float, float]:
    """The threshold maximising ``objective``, and the value achieved."""
    values = sweep.get(objective)
    if values is None or len(values) == 0:
        return 0.5, float("nan")
    index = int(np.nanargmax(values))
    return float(sweep["thresholds"][index]), float(values[index])


def bootstrap_metric(
    y_true: Any,
    y_pred: Any,
    *,
    task: str,
    metric: str,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Point estimate plus a percentile bootstrap confidence interval."""
    true, pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    point = compute_metrics(task, true, pred).get(metric, float("nan"))

    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(max(10, n_boot)):
        index = rng.integers(0, len(true), len(true))
        if task == "classification" and len(np.unique(true[index])) < 2:
            continue
        value = compute_metrics(task, true[index], pred[index]).get(metric, float("nan"))
        if np.isfinite(value):
            samples.append(float(value))

    if len(samples) < 10:
        return float(point), float("nan"), float("nan")
    low, high = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(low), float(high)


def compare_models_significance(
    y_true: Any, pred_a: Any, pred_b: Any, *, task: str
) -> dict[str, Any]:
    """Paired significance test between two models on the same test set.

    Classification uses McNemar's test on the discordant pairs; regression uses a
    paired t-test on the squared errors.
    """
    true = np.asarray(y_true).ravel()
    a, b = np.asarray(pred_a).ravel(), np.asarray(pred_b).ravel()

    if task == "classification":
        correct_a, correct_b = (a == true), (b == true)
        only_a = int(np.sum(correct_a & ~correct_b))
        only_b = int(np.sum(~correct_a & correct_b))
        n = only_a + only_b
        if n == 0:
            return {"test": "McNemar", "statistic": 0.0, "p_value": 1.0,
                    "only_a": 0, "only_b": 0, "significant": False}
        # Continuity-corrected chi-square with 1 degree of freedom.
        statistic = (abs(only_a - only_b) - 1) ** 2 / n
        from scipy import stats

        p_value = float(stats.chi2.sf(statistic, df=1))
        return {
            "test": "McNemar (chi-square, continuity corrected)",
            "statistic": float(statistic),
            "p_value": p_value,
            "only_a": only_a,
            "only_b": only_b,
            "significant": p_value < 0.05,
        }

    from scipy import stats

    errors_a = (true - a.astype(float)) ** 2
    errors_b = (true - b.astype(float)) ** 2
    statistic, p_value = stats.ttest_rel(errors_a, errors_b)
    return {
        "test": "Paired t-test on squared errors",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "mean_sq_error_a": float(errors_a.mean()),
        "mean_sq_error_b": float(errors_b.mean()),
        "significant": bool(p_value < 0.05),
    }


def _one_hot(values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(values), len(classes)), dtype=float)
    lookup = {label: index for index, label in enumerate(classes)}
    for row, value in enumerate(values):
        index = lookup.get(value)
        if index is not None:
            matrix[row, index] = 1.0
    return matrix
