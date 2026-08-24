"""Time-series feature engineering: lags, rolling statistics, differencing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_supervised_frame(
    frame: pd.DataFrame,
    target: str,
    *,
    lags: list[int] | None = None,
    rolling: list[int] | None = None,
    difference: int = 0,
    datetime_column: str | None = None,
    horizon: int = 1,
    extra_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Turn a time series into a supervised learning table.

    The target becomes the value ``horizon`` steps ahead; the features are past
    lags and rolling statistics of the series.  Rows whose window is incomplete
    are dropped, which is why the returned frame is shorter than the input.
    """
    lags = lags or [1, 2, 3]
    rolling = rolling or []
    log: list[str] = []

    work = frame.copy()
    if datetime_column and datetime_column in work.columns:
        work[datetime_column] = pd.to_datetime(work[datetime_column], errors="coerce")
        work = work.dropna(subset=[datetime_column]).sort_values(datetime_column)
        log.append(f"Sorted by {datetime_column}")

    series = pd.to_numeric(work[target], errors="coerce")
    for _ in range(max(0, int(difference))):
        series = series.diff()
    if difference:
        log.append(f"Applied {difference}-order differencing")

    features = pd.DataFrame(index=work.index)
    for lag in sorted({int(l) for l in lags if int(l) > 0}):
        features[f"{target}_lag{lag}"] = series.shift(lag)
    for window in sorted({int(w) for w in rolling if int(w) > 1}):
        shifted = series.shift(1)  # shift first so the window never sees the present
        features[f"{target}_roll{window}_mean"] = shifted.rolling(window).mean()
        features[f"{target}_roll{window}_std"] = shifted.rolling(window).std()
        features[f"{target}_roll{window}_min"] = shifted.rolling(window).min()
        features[f"{target}_roll{window}_max"] = shifted.rolling(window).max()
    if rolling:
        log.append(f"Rolling statistics over windows {sorted(set(rolling))}")

    if datetime_column and datetime_column in work.columns:
        stamps = work[datetime_column]
        features["ts_month"] = stamps.dt.month.to_numpy(dtype=float)
        features["ts_dayofweek"] = stamps.dt.dayofweek.to_numpy(dtype=float)
        features["ts_day"] = stamps.dt.day.to_numpy(dtype=float)
        features["ts_hour"] = stamps.dt.hour.to_numpy(dtype=float)

    for column in extra_columns or []:
        if column in work.columns and column != target:
            features[column] = work[column]

    features[target] = series.shift(-max(0, horizon - 1))
    result = features.dropna().reset_index(drop=True)
    log.append(f"Built {result.shape[1] - 1} features from {len(lags)} lag(s); {len(result):,} usable rows")
    return result, log


def seasonal_decompose(
    values: pd.Series, period: int = 12
) -> dict[str, np.ndarray]:
    """Classic additive decomposition into trend / seasonal / residual.

    Implemented directly so the studio does not require statsmodels.
    """
    series = pd.to_numeric(values, errors="coerce").interpolate().bfill().ffill()
    period = max(2, int(period))
    if len(series) < 2 * period:
        raise ValueError(f"Need at least {2 * period} points to decompose with period {period}.")

    trend = series.rolling(window=period, center=True, min_periods=1).mean()
    detrended = series - trend

    # Average each position within the cycle, then centre the seasonal profile.
    position = np.arange(len(series)) % period
    seasonal_means = pd.Series(detrended.to_numpy(), index=position).groupby(level=0).mean()
    seasonal_means -= seasonal_means.mean()
    seasonal = seasonal_means.reindex(position).to_numpy()

    residual = series.to_numpy() - trend.to_numpy() - seasonal
    return {
        "observed": series.to_numpy(dtype=float),
        "trend": trend.to_numpy(dtype=float),
        "seasonal": seasonal.astype(float),
        "residual": residual.astype(float),
    }


def autocorrelation(values: pd.Series, max_lag: int = 40) -> np.ndarray:
    """Sample autocorrelation function, used by the time-series diagnostics plot."""
    series = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(series) < 3:
        return np.zeros(1)
    series = series - series.mean()
    denominator = float(np.dot(series, series)) or 1.0
    max_lag = min(max_lag, len(series) - 1)
    return np.array(
        [float(np.dot(series[: len(series) - lag], series[lag:]) / denominator) for lag in range(max_lag + 1)]
    )


def rolling_forecast_origin(n_samples: int, *, initial: float = 0.6, steps: int = 5) -> list[tuple[int, int]]:
    """(train_end, test_end) index pairs for expanding-window backtesting."""
    start = max(int(n_samples * initial), 2)
    if start >= n_samples - 1:
        return [(max(n_samples - 1, 1), n_samples)]
    remaining = n_samples - start
    size = max(1, remaining // max(1, steps))
    windows = []
    cursor = start
    while cursor < n_samples:
        end = min(cursor + size, n_samples)
        windows.append((cursor, end))
        cursor = end
    return windows


def summarise(values: pd.Series) -> dict[str, Any]:
    """Quick descriptive statistics shown next to the time-series preview."""
    series = pd.to_numeric(values, errors="coerce").dropna()
    if series.empty:
        return {}
    diffs = series.diff().dropna()
    return {
        "n": int(len(series)),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "trend_per_step": float(np.polyfit(np.arange(len(series)), series.to_numpy(), 1)[0]) if len(series) > 2 else 0.0,
        "volatility": float(diffs.std()) if not diffs.empty else 0.0,
    }
