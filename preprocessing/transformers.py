"""Custom scikit-learn transformers used by the pipeline builder.

Each one follows the standard fit/transform contract and implements
``get_feature_names_out`` so feature importance and SHAP plots can label their
axes with meaningful names.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _resolve_names(fitted: list[str], input_features) -> np.ndarray:
    """Prefer the names sklearn threads in over the ones captured during fit.

    A ``Pipeline`` passes the upstream step's output names into
    ``get_feature_names_out``.  Those are the real column names; the ones we saw
    during ``fit`` are synthetic (``x0``, ``x1``, ...) whenever the previous step
    handed us a bare numpy array.  Ignoring them makes separate ColumnTransformer
    branches emit identical names, which sklearn rejects as a collision.
    """
    if input_features is not None:
        names = [str(n) for n in input_features]
        if len(names) == len(fitted):
            return np.asarray(names, dtype=object)
    return np.asarray(fitted, dtype=object)


class LogTransformer(BaseEstimator, TransformerMixin):
    """Signed ``log1p`` transform that tolerates zeros and negative values.

    Works positionally on arrays: by the time this runs inside the numeric
    branch the imputer has already replaced the DataFrame with a bare ndarray,
    so ``all_columns`` supplies the column order used to resolve ``columns``.
    """

    def __init__(self, columns: list[str] | None = None, all_columns: list[str] | None = None) -> None:
        self.columns = columns
        self.all_columns = all_columns

    def fit(self, X, y=None):  # noqa: N803 - sklearn API
        array = _as_array(X)
        self.n_features_in_ = array.shape[1]
        self.names_ = _positional_names(self.all_columns, self.n_features_in_)
        if self.columns is None:
            self.indices_ = list(range(self.n_features_in_))
        else:
            self.indices_ = [self.names_.index(c) for c in self.columns if c in self.names_]
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "indices_")
        array = _as_array(X).astype(float, copy=True)
        for index in self.indices_:
            if index < array.shape[1]:
                values = array[:, index]
                array[:, index] = np.sign(values) * np.log1p(np.abs(values))
        return array

    def get_feature_names_out(self, input_features=None):
        return _resolve_names(self.names_, input_features)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns at bounds learned from the training data.

    ``method`` is one of ``iqr`` (Tukey fences) or ``zscore``.  Bounds are fitted
    on the training fold only, so no test information leaks in.
    """

    def __init__(
        self, method: str = "iqr", threshold: float = 1.5, all_columns: list[str] | None = None
    ) -> None:
        self.method = method
        self.threshold = threshold
        self.all_columns = all_columns

    def fit(self, X, y=None):  # noqa: N803
        array = _as_array(X).astype(float, copy=False)
        self.n_features_in_ = array.shape[1]
        self.names_ = _positional_names(self.all_columns, self.n_features_in_)
        self.lower_ = np.full(self.n_features_in_, -np.inf)
        self.upper_ = np.full(self.n_features_in_, np.inf)

        for index in range(self.n_features_in_):
            values = array[:, index]
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            if self.method == "zscore":
                mean, std = float(values.mean()), float(values.std())
                std = std if std > 0 else 1.0
                self.lower_[index] = mean - self.threshold * std
                self.upper_[index] = mean + self.threshold * std
            else:
                q1, q3 = np.percentile(values, [25, 75])
                iqr = float(q3 - q1)
                self.lower_[index] = float(q1) - self.threshold * iqr
                self.upper_[index] = float(q3) + self.threshold * iqr
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "lower_")
        array = _as_array(X).astype(float, copy=True)
        width = min(array.shape[1], self.n_features_in_)
        array[:, :width] = np.clip(array[:, :width], self.lower_[:width], self.upper_[:width])
        return array

    def get_feature_names_out(self, input_features=None):
        return _resolve_names(self.names_, input_features)


class DateTimeExpander(BaseEstimator, TransformerMixin):
    """Turn datetime columns into cyclical and calendar features."""

    def __init__(self, include_cyclical: bool = True) -> None:
        self.include_cyclical = include_cyclical

    def fit(self, X, y=None):  # noqa: N803
        frame = _as_frame(X)
        self.feature_names_in_ = list(frame.columns)
        names: list[str] = []
        for column in frame.columns:
            names += [f"{column}_{part}" for part in ("year", "month", "day", "dayofweek", "hour")]
            if self.include_cyclical:
                names += [f"{column}_month_sin", f"{column}_month_cos",
                          f"{column}_dow_sin", f"{column}_dow_cos"]
        self.feature_names_out_ = names
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "feature_names_out_")
        frame = _as_frame(X, self.feature_names_in_)
        pieces: dict[str, np.ndarray] = {}
        for column in self.feature_names_in_:
            values = pd.to_datetime(frame[column], errors="coerce")
            pieces[f"{column}_year"] = values.dt.year.to_numpy(dtype="float64")
            month = values.dt.month.to_numpy(dtype="float64")
            dayofweek = values.dt.dayofweek.to_numpy(dtype="float64")
            pieces[f"{column}_month"] = month
            pieces[f"{column}_day"] = values.dt.day.to_numpy(dtype="float64")
            pieces[f"{column}_dayofweek"] = dayofweek
            pieces[f"{column}_hour"] = values.dt.hour.to_numpy(dtype="float64")
            if self.include_cyclical:
                pieces[f"{column}_month_sin"] = np.sin(2 * np.pi * month / 12)
                pieces[f"{column}_month_cos"] = np.cos(2 * np.pi * month / 12)
                pieces[f"{column}_dow_sin"] = np.sin(2 * np.pi * dayofweek / 7)
                pieces[f"{column}_dow_cos"] = np.cos(2 * np.pi * dayofweek / 7)

        result = pd.DataFrame(pieces, index=frame.index)[self.feature_names_out_]
        return result.fillna(0.0).to_numpy(dtype="float64")

    def get_feature_names_out(self, input_features=None):
        sources = _resolve_names(self.feature_names_in_, input_features)
        names: list[str] = []
        for column in sources:
            names += [f"{column}_{part}" for part in ("year", "month", "day", "dayofweek", "hour")]
            if self.include_cyclical:
                names += [f"{column}_month_sin", f"{column}_month_cos",
                          f"{column}_dow_sin", f"{column}_dow_cos"]
        return np.asarray(names, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with how often it appeared in training."""

    def __init__(self, normalize: bool = True, unknown_value: float = 0.0) -> None:
        self.normalize = normalize
        self.unknown_value = unknown_value

    def fit(self, X, y=None):  # noqa: N803
        frame = _as_frame(X)
        self.feature_names_in_ = list(frame.columns)
        self.frequencies_ = {}
        for column in frame.columns:
            counts = frame[column].astype("object").value_counts(normalize=self.normalize)
            self.frequencies_[column] = counts.to_dict()
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "frequencies_")
        frame = _as_frame(X, self.feature_names_in_)
        columns = []
        for column in self.feature_names_in_:
            mapping = self.frequencies_.get(column, {})
            mapped = frame[column].astype("object").map(mapping)
            columns.append(pd.to_numeric(mapped, errors="coerce").fillna(self.unknown_value))
        return np.column_stack([c.to_numpy(dtype=float) for c in columns])

    def get_feature_names_out(self, input_features=None):
        sources = _resolve_names(self.feature_names_in_, input_features)
        return np.asarray([f"{c}_freq" for c in sources], dtype=object)


class SafeOrdinalEncoder(BaseEstimator, TransformerMixin):
    """Label-encode categories, mapping unseen values to ``-1`` instead of failing."""

    def fit(self, X, y=None):  # noqa: N803
        frame = _as_frame(X)
        self.feature_names_in_ = list(frame.columns)
        self.mappings_ = {}
        for column in frame.columns:
            categories = pd.Index(frame[column].astype("object").dropna().unique()).sort_values()
            self.mappings_[column] = {value: code for code, value in enumerate(categories)}
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "mappings_")
        frame = _as_frame(X, self.feature_names_in_)
        columns = []
        for column in self.feature_names_in_:
            mapping = self.mappings_.get(column, {})
            mapped = frame[column].astype("object").map(mapping)
            columns.append(pd.to_numeric(mapped, errors="coerce").fillna(-1).to_numpy(dtype=float))
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features=None):
        return _resolve_names(self.feature_names_in_, input_features)


class CategoryCaster(BaseEstimator, TransformerMixin):
    """Normalise categorical columns to strings before imputing or encoding.

    Categorical columns arrive as booleans, integers, floats or a mix of all
    three.  ``SimpleImputer`` rejects boolean dtypes outright and mixed columns
    make the encoders inconsistent, so everything is cast to text first, with
    missing values preserved as ``NaN`` for the imputer to handle.
    """

    def fit(self, X, y=None):  # noqa: N803
        frame = _as_frame(X)
        self.feature_names_in_ = list(frame.columns)
        return self

    def transform(self, X):  # noqa: N803
        check_is_fitted(self, "feature_names_in_")
        frame = _as_frame(X, self.feature_names_in_)
        result = pd.DataFrame(index=frame.index)
        for column in frame.columns:
            series = frame[column]
            missing = series.isna()
            values = series.astype("object").astype(str)
            result[column] = values.mask(missing, other=np.nan)
        return result

    def get_feature_names_out(self, input_features=None):
        return _resolve_names(self.feature_names_in_, input_features)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Pick a single column and return it as a 1-D array (for text vectorisers)."""

    def __init__(self, column: str) -> None:
        self.column = column

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        frame = _as_frame(X)
        if self.column in frame.columns:
            series = frame[self.column]
        else:
            series = frame.iloc[:, 0]
        return series.fillna("").astype(str).to_numpy()

    def get_feature_names_out(self, input_features=None):
        if input_features is not None and len(list(input_features)) == 1:
            return np.asarray([str(list(input_features)[0])], dtype=object)
        return np.asarray([self.column or "text"], dtype=object)


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Densify sparse matrices for estimators that cannot consume them."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def _as_array(X) -> np.ndarray:  # noqa: N803
    """Coerce any tabular input to a 2-D numpy array."""
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return np.asarray(X.to_numpy())
    array = np.asarray(X)
    return array.reshape(-1, 1) if array.ndim == 1 else array


def _positional_names(names: list[str] | None, width: int) -> list[str]:
    """Use the supplied column order when it matches, else positional labels."""
    if names and len(names) == width:
        return [str(n) for n in names]
    return [f"x{i}" for i in range(width)]


def _as_frame(X, columns: list[str] | None = None) -> pd.DataFrame:  # noqa: N803
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame()
    array = np.asarray(X)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    names = columns if columns is not None else [f"x{i}" for i in range(array.shape[1])]
    return pd.DataFrame(array, columns=names[: array.shape[1]])
