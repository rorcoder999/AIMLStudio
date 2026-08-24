"""Dataset profiling: per-column statistics, missingness, class balance, drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from utils.state import Dataset


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    inferred: str
    missing: int
    missing_pct: float
    unique: int
    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    maximum: float | None = None
    skew: float | None = None
    top_values: list[tuple[Any, int]] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        def fmt(value: float | None) -> str:
            if value is None or not np.isfinite(value):
                return "-"
            if abs(value) >= 1e6 or (value != 0 and abs(value) < 1e-3):
                return f"{value:.3e}"
            return f"{value:,.4g}"

        return {
            "Column": self.name,
            "Type": self.inferred,
            "Dtype": self.dtype,
            "Missing": f"{self.missing} ({self.missing_pct:.1f}%)",
            "Unique": f"{self.unique:,}",
            "Mean": fmt(self.mean),
            "Std": fmt(self.std),
            "Min": fmt(self.minimum),
            "25%": fmt(self.q25),
            "50%": fmt(self.median),
            "75%": fmt(self.q75),
            "Max": fmt(self.maximum),
        }


@dataclass
class DataProfile:
    n_rows: int
    n_cols: int
    memory_bytes: int
    duplicate_rows: int
    columns: list[ColumnProfile]
    type_counts: dict[str, int]
    target: str | None = None
    class_distribution: dict[str, int] | None = None
    imbalance_ratio: float | None = None

    @property
    def total_missing(self) -> int:
        return sum(c.missing for c in self.columns)

    @property
    def is_imbalanced(self) -> bool:
        return bool(self.imbalance_ratio is not None and self.imbalance_ratio >= 3.0)

    def summary_lines(self) -> list[str]:
        lines = [
            f"Rows: {self.n_rows:,}",
            f"Columns: {self.n_cols}",
            f"Missing cells: {self.total_missing:,}",
            f"Duplicate rows: {self.duplicate_rows:,}",
            f"Memory: {self.memory_bytes / 1024 / 1024:.2f} MB",
        ]
        types = ", ".join(f"{k} x{v}" for k, v in sorted(self.type_counts.items()))
        lines.append(f"Types: {types}")
        if self.class_distribution:
            classes = len(self.class_distribution)
            lines.append(f"Target classes: {classes} (imbalance {self.imbalance_ratio:.1f}:1)")
        return lines


def profile_dataset(dataset: Dataset, *, max_top_values: int = 5) -> DataProfile:
    frame = dataset.frame
    columns: list[ColumnProfile] = []

    for name in frame.columns:
        series = frame[name]
        inferred = dataset.feature_types.get(str(name), "unknown")
        missing = int(series.isna().sum())
        profile = ColumnProfile(
            name=str(name),
            dtype=str(series.dtype),
            inferred=inferred,
            missing=missing,
            missing_pct=100.0 * missing / max(len(frame), 1),
            unique=int(series.nunique(dropna=True)),
        )

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            if not values.empty:
                profile.mean = float(values.mean())
                profile.std = float(values.std())
                profile.minimum = float(values.min())
                profile.q25 = float(values.quantile(0.25))
                profile.median = float(values.median())
                profile.q75 = float(values.quantile(0.75))
                profile.maximum = float(values.max())
                profile.skew = float(values.skew()) if len(values) > 2 else 0.0
        else:
            counts = series.value_counts(dropna=True).head(max_top_values)
            profile.top_values = [(idx, int(cnt)) for idx, cnt in counts.items()]

        columns.append(profile)

    type_counts: dict[str, int] = {}
    for column in columns:
        type_counts[column.inferred] = type_counts.get(column.inferred, 0) + 1

    profile = DataProfile(
        n_rows=len(frame),
        n_cols=frame.shape[1],
        memory_bytes=int(frame.memory_usage(deep=True).sum()),
        duplicate_rows=int(frame.duplicated().sum()),
        columns=columns,
        type_counts=type_counts,
        target=dataset.target,
    )

    if dataset.target and dataset.target in frame.columns:
        distribution = class_distribution(frame[dataset.target])
        if distribution is not None:
            profile.class_distribution = distribution
            counts = list(distribution.values())
            profile.imbalance_ratio = max(counts) / max(min(counts), 1)

    return profile


def class_distribution(series: pd.Series, *, max_classes: int = 50) -> dict[str, int] | None:
    """Class counts, or ``None`` when the column is clearly continuous."""
    unique = series.nunique(dropna=True)
    if unique == 0 or unique > max_classes:
        return None
    if pd.api.types.is_float_dtype(series) and unique > 20:
        return None
    counts = series.value_counts(dropna=True).sort_index()
    return {str(idx): int(value) for idx, value in counts.items()}


def missing_value_summary(frame: pd.DataFrame) -> pd.DataFrame:
    missing = frame.isna().sum()
    result = pd.DataFrame(
        {
            "column": missing.index.astype(str),
            "missing": missing.to_numpy(),
            "percent": (100.0 * missing / max(len(frame), 1)).to_numpy(),
        }
    )
    return result[result["missing"] > 0].sort_values("missing", ascending=False)


def correlation_matrix(frame: pd.DataFrame, *, method: str = "pearson") -> pd.DataFrame:
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(method=method)


def suggest_preprocessing(profile: DataProfile) -> list[str]:
    """Plain-language recommendations shown on the data page."""
    tips: list[str] = []
    heavy_missing = [c for c in profile.columns if c.missing_pct > 40]
    some_missing = [c for c in profile.columns if 0 < c.missing_pct <= 40]

    if heavy_missing:
        names = ", ".join(c.name for c in heavy_missing[:4])
        tips.append(f"{len(heavy_missing)} column(s) are >40% empty ({names}) - consider dropping them.")
    if some_missing:
        tips.append(f"{len(some_missing)} column(s) have gaps - median/mode imputation is a safe default.")
    if profile.duplicate_rows:
        tips.append(f"{profile.duplicate_rows:,} duplicate rows found - de-duplicating usually helps.")

    skewed = [c for c in profile.columns if c.skew is not None and abs(c.skew) > 2]
    if skewed:
        names = ", ".join(c.name for c in skewed[:4])
        tips.append(f"Strongly skewed: {names} - a log transform may help linear models.")

    high_card = [
        c for c in profile.columns if c.inferred == "categorical" and c.unique > 20
    ]
    if high_card:
        names = ", ".join(c.name for c in high_card[:4])
        tips.append(f"High-cardinality categoricals ({names}) - prefer target or frequency encoding.")

    if profile.is_imbalanced:
        tips.append(
            f"Classes are imbalanced ({profile.imbalance_ratio:.1f}:1) - try SMOTE/ADASYN "
            "or class weights, and tune the decision threshold."
        )
    if profile.n_cols > 100:
        tips.append(f"{profile.n_cols} features - PCA or feature selection will speed training up.")
    if profile.n_rows < 100:
        tips.append("Very small dataset - prefer cross-validation over a single split.")

    if not tips:
        tips.append("This dataset looks clean - scaling plus a gradient-boosted model is a strong start.")
    return tips


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, *, threshold: float = 0.2
) -> pd.DataFrame:
    """Population Stability Index per shared column, flagging distribution shift.

    PSI < 0.1 is stable, 0.1-0.2 needs watching, > 0.2 is a meaningful shift.
    """
    rows: list[dict[str, Any]] = []
    shared = [c for c in reference.columns if c in current.columns]

    for column in shared:
        ref_series = reference[column].dropna()
        cur_series = current[column].dropna()
        if ref_series.empty or cur_series.empty:
            continue

        if pd.api.types.is_numeric_dtype(ref_series) and pd.api.types.is_numeric_dtype(cur_series):
            psi = _numeric_psi(ref_series.to_numpy(float), cur_series.to_numpy(float))
        else:
            psi = _categorical_psi(ref_series.astype(str), cur_series.astype(str))

        rows.append(
            {
                "column": str(column),
                "psi": psi,
                "status": "shifted" if psi > threshold else ("watch" if psi > 0.1 else "stable"),
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values("psi", ascending=False) if not result.empty else result


def _numeric_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    return _psi_from_counts(ref_counts, cur_counts)


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    categories = sorted(set(reference.unique()) | set(current.unique()))
    ref_counts = np.array([(reference == c).sum() for c in categories], dtype=float)
    cur_counts = np.array([(current == c).sum() for c in categories], dtype=float)
    return _psi_from_counts(ref_counts, cur_counts)


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
