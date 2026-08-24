"""Train/test splitting and cross-validation strategy selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from utils.state import Dataset, SplitConfig

CV_METHODS = {
    "kfold": "K-Fold",
    "stratified": "Stratified K-Fold",
    "timeseries": "Time-series split",
    "loo": "Leave-one-out",
}


class SplitError(Exception):
    """Raised with a user-facing message when a split cannot be produced."""


def split_dataset(
    frame: pd.DataFrame,
    target: str,
    config: SplitConfig,
    *,
    task: str = "classification",
    datetime_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train/test, honouring stratification or chronological order."""
    if target not in frame.columns:
        raise SplitError(f"Target column '{target}' is not in the data.")

    features = frame.drop(columns=[target])
    labels = frame[target]

    if len(frame) < 5:
        raise SplitError("At least 5 rows are needed to train and evaluate a model.")

    if config.time_based:
        if datetime_column and datetime_column in features.columns:
            order = pd.to_datetime(features[datetime_column], errors="coerce").argsort()
            features = features.iloc[order].reset_index(drop=True)
            labels = labels.iloc[order].reset_index(drop=True)
        cut = int(len(frame) * (1 - config.test_size))
        cut = min(max(cut, 1), len(frame) - 1)
        return (
            features.iloc[:cut].reset_index(drop=True),
            features.iloc[cut:].reset_index(drop=True),
            labels.iloc[:cut].reset_index(drop=True),
            labels.iloc[cut:].reset_index(drop=True),
        )

    stratify = None
    if config.stratify and task == "classification":
        counts = labels.value_counts()
        # Stratification needs at least one sample per class on each side.
        if counts.min() >= 2 and len(counts) < len(labels) * 0.5:
            stratify = labels

    try:
        return train_test_split(
            features,
            labels,
            test_size=config.test_size,
            random_state=config.random_state,
            shuffle=config.shuffle,
            stratify=stratify,
        )
    except ValueError as exc:
        # Fall back to an unstratified split rather than failing the run.
        if stratify is not None:
            return train_test_split(
                features,
                labels,
                test_size=config.test_size,
                random_state=config.random_state,
                shuffle=config.shuffle,
            )
        raise SplitError(str(exc)) from exc


def make_cv(config: SplitConfig, *, task: str, y: Any = None) -> Any:
    """Build the configured cross-validation splitter, clamped to what the data allows."""
    folds = max(2, int(config.cv_folds))

    if config.cv_method == "loo":
        return LeaveOneOut()
    if config.cv_method == "timeseries":
        return TimeSeriesSplit(n_splits=folds)
    if config.cv_method == "stratified" or (task == "classification" and config.cv_method == "kfold"):
        if y is not None:
            counts = pd.Series(y).value_counts()
            if counts.min() < folds:
                folds = max(2, int(counts.min()))
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.random_state)
    return KFold(n_splits=folds, shuffle=config.shuffle, random_state=config.random_state if config.shuffle else None)


def default_scoring(task: str) -> str:
    return {
        "classification": "f1_weighted",
        "regression": "r2",
        "clustering": "adjusted_rand_score",
    }.get(task, "accuracy")


SCORING_OPTIONS = {
    "classification": [
        "accuracy",
        "f1_weighted",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "roc_auc",
        "roc_auc_ovr_weighted",
        "balanced_accuracy",
        "neg_log_loss",
    ],
    "regression": [
        "r2",
        "neg_root_mean_squared_error",
        "neg_mean_absolute_error",
        "neg_mean_squared_error",
        "neg_mean_absolute_percentage_error",
        "explained_variance",
    ],
    "clustering": ["adjusted_rand_score", "silhouette"],
}


def learning_curve_sizes(n_samples: int, points: int = 6) -> np.ndarray:
    """Training-set fractions for the learning-curve plot."""
    lowest = max(0.1, 20.0 / max(n_samples, 1))
    return np.linspace(min(lowest, 0.5), 1.0, points)


def describe_split(
    config: SplitConfig, n_rows: int, task: str
) -> str:
    train = int(n_rows * (1 - config.test_size))
    test = n_rows - train
    parts = [f"{train:,} train / {test:,} test ({int((1 - config.test_size) * 100)}/{int(config.test_size * 100)})"]
    if config.time_based:
        parts.append("chronological")
    elif config.stratify and task == "classification":
        parts.append("stratified")
    if config.use_cv:
        parts.append(f"{CV_METHODS.get(config.cv_method, config.cv_method)} x{config.cv_folds}")
    return " | ".join(parts)
