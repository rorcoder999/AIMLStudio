"""Translate the UI's preprocessing configuration into a scikit-learn pipeline.

Everything that can leak information (imputation statistics, scaler parameters,
encoders, PCA bases, outlier bounds) lives *inside* the pipeline, so it is fitted
on the training fold only.  Row-level operations that cannot be expressed as a
transformer -- dropping duplicates, removing outlier rows -- are applied to the
frame before the split by :func:`apply_frame_level_steps`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, FastICA
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (registers the estimator)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from preprocessing.transformers import (
    CategoryCaster,
    ColumnSelector,
    DateTimeExpander,
    FrequencyEncoder,
    LogTransformer,
    OutlierClipper,
    SafeOrdinalEncoder,
)
from utils import optional
from utils.state import Dataset

SCALERS = {
    "none": None,
    "standard": lambda: StandardScaler(),
    "minmax": lambda: MinMaxScaler(),
    "robust": lambda: RobustScaler(),
    "maxabs": lambda: MaxAbsScaler(),
    "quantile": lambda: QuantileTransformer(output_distribution="normal", n_quantiles=100),
    "power": lambda: PowerTransformer(method="yeo-johnson"),
}

SCALER_LABELS = {
    "none": "None",
    "standard": "Standardise (z-score)",
    "minmax": "Normalise (min-max)",
    "robust": "Robust (median/IQR)",
    "maxabs": "Max-abs",
    "quantile": "Quantile -> normal",
    "power": "Power (Yeo-Johnson)",
}

NUMERIC_IMPUTERS = {
    "none": "Leave as-is",
    "mean": "Mean",
    "median": "Median",
    "most_frequent": "Mode",
    "constant": "Constant (0)",
    "knn": "KNN impute",
    "iterative": "Iterative (MissForest-style)",
    "ffill": "Forward fill",
    "bfill": "Back fill",
    "drop": "Drop rows with gaps",
}

CATEGORICAL_IMPUTERS = {
    "none": "Leave as-is",
    "most_frequent": "Mode",
    "constant": "Constant ('missing')",
    "ffill": "Forward fill",
    "bfill": "Back fill",
    "drop": "Drop rows with gaps",
}

ENCODERS = {
    "onehot": "One-hot",
    "ordinal": "Label / ordinal",
    "target": "Target encoding",
    "frequency": "Frequency encoding",
    "drop": "Drop categoricals",
}

OUTLIER_METHODS = {
    "none": "No outlier handling",
    "iqr": "IQR (Tukey fences)",
    "zscore": "Z-score",
    "isolation_forest": "Isolation Forest",
}

DIM_REDUCTION = {"none": "None", "pca": "PCA", "ica": "FastICA"}

FEATURE_SELECTION = {
    "none": "None",
    "variance": "Variance threshold",
    "kbest_f": "SelectKBest (F-test)",
    "kbest_mi": "SelectKBest (mutual info)",
    "rfe": "Recursive feature elimination",
}

IMBALANCE_METHODS = {
    "none": "None",
    "smote": "SMOTE",
    "borderline_smote": "Borderline SMOTE",
    "svm_smote": "SVM SMOTE",
    "adasyn": "ADASYN",
    "random_over": "Random oversample",
    "random_under": "Random undersample",
    "class_weight": "Class weights (no resampling)",
}


class PreprocessingError(Exception):
    """Raised with a user-facing message when a configuration cannot be built."""


# --------------------------------------------------------------- frame-level
def apply_frame_level_steps(
    frame: pd.DataFrame,
    config: dict[str, Any],
    *,
    target: str | None = None,
    feature_types: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply row-dropping steps that must happen before the train/test split.

    Returns the new frame and a log of what was done, which the UI shows in the
    pipeline summary.
    """
    log: list[str] = []
    frame = frame.copy()
    feature_types = feature_types or {}

    drop = [c for c in config.get("drop_columns", []) if c in frame.columns and c != target]
    if drop:
        frame = frame.drop(columns=drop)
        log.append(f"Dropped {len(drop)} column(s): {', '.join(drop[:6])}")

    if config.get("drop_duplicates"):
        before = len(frame)
        frame = frame.drop_duplicates()
        if before != len(frame):
            log.append(f"Removed {before - len(frame):,} duplicate rows")

    # Rows whose target is unknown are unusable for supervised learning.
    if target and target in frame.columns:
        before = len(frame)
        frame = frame.dropna(subset=[target])
        if before != len(frame):
            log.append(f"Dropped {before - len(frame):,} rows with a missing target")

    numeric_mode = config.get("numeric_impute", "median")
    categorical_mode = config.get("categorical_impute", "most_frequent")
    if "drop" in (numeric_mode, categorical_mode):
        subset = [
            c
            for c in frame.columns
            if c != target
            and (
                (numeric_mode == "drop" and feature_types.get(c) == "numeric")
                or (categorical_mode == "drop" and feature_types.get(c) in {"categorical", "text"})
            )
        ]
        if subset:
            before = len(frame)
            frame = frame.dropna(subset=subset)
            if before != len(frame):
                log.append(f"Dropped {before - len(frame):,} rows with missing values")

    outliers = config.get("outliers", {})
    if outliers.get("method", "none") != "none" and outliers.get("action") == "remove":
        frame, removed = _remove_outlier_rows(frame, outliers, target)
        if removed:
            log.append(f"Removed {removed:,} outlier rows ({outliers['method']})")

    if frame.empty:
        raise PreprocessingError(
            "Every row was filtered out. Relax the missing-value or outlier settings."
        )
    return frame, log


def _remove_outlier_rows(
    frame: pd.DataFrame, config: dict[str, Any], target: str | None
) -> tuple[pd.DataFrame, int]:
    numeric = frame.select_dtypes(include=[np.number])
    if target and target in numeric.columns:
        numeric = numeric.drop(columns=[target])
    if numeric.empty:
        return frame, 0

    values = numeric.fillna(numeric.median(numeric_only=True))
    method = config.get("method", "iqr")
    threshold = float(config.get("threshold", 1.5))

    if method == "zscore":
        std = values.std().replace(0, 1)
        scores = ((values - values.mean()) / std).abs()
        keep = (scores <= threshold).all(axis=1)
    elif method == "isolation_forest":
        contamination = float(config.get("contamination", 0.05))
        detector = IsolationForest(contamination=contamination, random_state=42)
        keep = pd.Series(detector.fit_predict(values) == 1, index=frame.index)
    else:
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = (q3 - q1).replace(0, np.nan)
        low, high = q1 - threshold * iqr, q3 + threshold * iqr
        keep = ((values >= low) | low.isna()) & ((values <= high) | high.isna())
        keep = keep.all(axis=1)

    removed = int((~keep).sum())
    # Never throw away more than half the data on an automatic rule.
    if removed > len(frame) * 0.5:
        return frame, 0
    return frame.loc[keep].reset_index(drop=True), removed


# ------------------------------------------------------------- column pipelines
def _numeric_pipeline(config: dict[str, Any], columns: list[str]) -> Pipeline:
    steps: list[tuple[str, Any]] = []

    mode = config.get("numeric_impute", "median")
    if mode in {"mean", "median", "most_frequent"}:
        steps.append(("impute", SimpleImputer(strategy=mode)))
    elif mode == "constant":
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=0.0)))
    elif mode == "knn":
        k = int(config.get("numeric_impute_knn_k", 5))
        steps.append(("impute", KNNImputer(n_neighbors=max(1, k))))
    elif mode == "iterative":
        steps.append(("impute", IterativeImputer(max_iter=10, random_state=42, sample_posterior=False)))
    else:
        # ffill/bfill/none still need a guard so estimators never see NaN.
        steps.append(("impute", SimpleImputer(strategy="median")))

    log_columns = [c for c in config.get("log_transform", []) if c in columns]
    if log_columns:
        steps.append(("log", LogTransformer(columns=log_columns, all_columns=list(columns))))

    outliers = config.get("outliers", {})
    if outliers.get("method") in {"iqr", "zscore"} and outliers.get("action") == "clip":
        steps.append(
            (
                "clip",
                OutlierClipper(
                    method=outliers["method"],
                    threshold=float(outliers.get("threshold", 1.5)),
                    all_columns=list(columns),
                ),
            )
        )

    binning = config.get("binning", {})
    if binning.get("enabled") and binning.get("columns"):
        bins = int(binning.get("bins", 5))
        steps.append(
            (
                "bin",
                KBinsDiscretizer(
                    n_bins=max(2, bins),
                    encode="ordinal",
                    strategy=binning.get("strategy", "quantile"),
                    subsample=None,
                ),
            )
        )

    degree = int(config.get("polynomial_degree", 1))
    if degree > 1:
        steps.append(
            (
                "poly",
                PolynomialFeatures(
                    degree=degree,
                    interaction_only=bool(config.get("polynomial_interaction_only", False)),
                    include_bias=False,
                ),
            )
        )

    scaler_key = config.get("scaler", "standard")
    factory = SCALERS.get(scaler_key)
    if factory is not None:
        steps.append(("scale", factory()))

    return Pipeline(steps or [("passthrough", SimpleImputer(strategy="median"))])


def _categorical_pipeline(config: dict[str, Any], task: str) -> Pipeline:
    # Cast first: booleans and mixed-type columns break the imputer and encoders.
    steps: list[tuple[str, Any]] = [("cast", CategoryCaster())]

    mode = config.get("categorical_impute", "most_frequent")
    if mode == "most_frequent":
        steps.append(("impute", SimpleImputer(strategy="most_frequent")))
    else:
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value="missing")))

    encoder = config.get("encoder", "onehot")
    if encoder == "onehot":
        steps.append(
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                    max_categories=int(config.get("max_onehot_cardinality", 20)),
                    min_frequency=1,
                ),
            )
        )
    elif encoder == "ordinal":
        steps.append(("encode", SafeOrdinalEncoder()))
    elif encoder == "frequency":
        steps.append(("encode", FrequencyEncoder()))
    elif encoder == "target":
        target_type = "auto" if task == "classification" else "continuous"
        steps.append(("encode", TargetEncoder(target_type=target_type, random_state=42)))
    return Pipeline(steps)


def _text_pipeline(config: dict[str, Any]) -> Pipeline:
    text = config.get("text", {})
    max_features = int(text.get("max_features", 5000))
    ngram = (1, max(1, int(text.get("ngram_max", 2))))
    method = text.get("method", "tfidf")

    vectorizer: Any
    if method == "count":
        vectorizer = CountVectorizer(max_features=max_features, ngram_range=ngram, stop_words="english")
    elif method == "hashing":
        from sklearn.feature_extraction.text import HashingVectorizer

        vectorizer = HashingVectorizer(n_features=min(max_features, 2**14), alternate_sign=False)
    else:
        vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram, stop_words="english", sublinear_tf=True
        )
    return Pipeline([("select", ColumnSelector(text.get("column", ""))), ("vectorize", vectorizer)])


# ------------------------------------------------------------------- assembly
def build_column_transformer(
    dataset: Dataset,
    config: dict[str, Any],
    *,
    task: str,
    feature_columns: list[str] | None = None,
) -> ColumnTransformer:
    """Assemble the per-column-type branches into a single ColumnTransformer."""
    columns = feature_columns or dataset.feature_columns()
    types = dataset.feature_types
    dropped = set(config.get("drop_columns", []))

    text_column = (config.get("text") or {}).get("column")
    numeric, categorical, datetime_cols, text_cols = [], [], [], []
    for column in columns:
        if column in dropped or column == "__path__":
            continue
        kind = types.get(column, "numeric")
        if column == text_column and kind in {"text", "categorical"}:
            text_cols.append(column)
        elif kind == "numeric":
            numeric.append(column)
        elif kind == "datetime":
            datetime_cols.append(column)
        elif kind == "text":
            # Unselected free-text columns are treated as categorical labels.
            categorical.append(column)
        elif kind in {"categorical", "boolean"}:
            categorical.append(column)

    branches: list[tuple[str, Any, Any]] = []
    if numeric:
        branches.append(("numeric", _numeric_pipeline(config, numeric), numeric))
    if categorical and config.get("encoder") != "drop":
        branches.append(("categorical", _categorical_pipeline(config, task), categorical))
    if datetime_cols:
        branches.append(("datetime", DateTimeExpander(), datetime_cols))
    for index, column in enumerate(text_cols):
        text_config = dict(config)
        text_config["text"] = {**config.get("text", {}), "column": column}
        branches.append((f"text{index}", _text_pipeline(text_config), [column]))

    if not branches:
        raise PreprocessingError(
            "No usable feature columns remain. Check the drop list and the target selection."
        )

    return ColumnTransformer(
        branches,
        remainder="drop",
        sparse_threshold=0.0,
        # Plain names read better, but TF-IDF tokens can collide with real column
        # names, and sklearn rejects duplicates - so prefix when text is in play.
        verbose_feature_names_out=bool(text_cols),
    )


def build_preprocessor(
    dataset: Dataset,
    config: dict[str, Any],
    *,
    task: str,
    feature_columns: list[str] | None = None,
    estimator_for_rfe: Any = None,
) -> Pipeline:
    """Full preprocessing pipeline: columns -> dimensionality -> selection."""
    steps: list[tuple[str, Any]] = [
        ("columns", build_column_transformer(dataset, config, task=task, feature_columns=feature_columns))
    ]

    selection = config.get("feature_selection", {})
    method = selection.get("method", "none")
    if method != "none":
        steps.append(("select", _feature_selector(method, selection, task, estimator_for_rfe)))

    dimensionality = config.get("dimensionality", {})
    dim_method = dimensionality.get("method", "none")
    if dim_method == "pca":
        components = int(dimensionality.get("n_components", 2))
        steps.append(("pca", PCA(n_components=max(1, components), random_state=42)))
    elif dim_method == "ica":
        components = int(dimensionality.get("n_components", 2))
        steps.append(("ica", FastICA(n_components=max(1, components), random_state=42, max_iter=500)))

    return Pipeline(steps)


def _feature_selector(method: str, config: dict[str, Any], task: str, estimator: Any) -> Any:
    k = max(1, int(config.get("k", 10)))
    if method == "variance":
        return VarianceThreshold(threshold=float(config.get("threshold", 0.0)))
    if method == "kbest_f":
        score_func = f_classif if task == "classification" else f_regression
        return SelectKBest(score_func=score_func, k=k)
    if method == "kbest_mi":
        score_func = mutual_info_classif if task == "classification" else mutual_info_regression
        return SelectKBest(score_func=score_func, k=k)
    if method == "rfe":
        if estimator is None:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            estimator = (
                RandomForestClassifier(n_estimators=50, random_state=42)
                if task == "classification"
                else RandomForestRegressor(n_estimators=50, random_state=42)
            )
        return RFE(estimator=estimator, n_features_to_select=k)
    return VarianceThreshold(threshold=0.0)


def build_resampler(config: dict[str, Any], *, random_state: int = 42) -> Any | None:
    """Instantiate the configured imbalanced-learn resampler, if any."""
    imbalance = config.get("imbalance", {})
    method = imbalance.get("method", "none")
    if method in {"none", "class_weight"}:
        return None
    if not optional.has("imblearn"):
        raise PreprocessingError(optional.missing_reason("imblearn"))

    k_neighbors = max(1, int(imbalance.get("k_neighbors", 5)))
    ratio = float(imbalance.get("ratio", 1.0))
    strategy: Any = "auto" if ratio >= 1.0 else ratio

    from imblearn.over_sampling import (  # type: ignore[import-not-found]
        ADASYN,
        SMOTE,
        BorderlineSMOTE,
        RandomOverSampler,
        SVMSMOTE,
    )
    from imblearn.under_sampling import RandomUnderSampler  # type: ignore[import-not-found]

    builders = {
        "smote": lambda: SMOTE(random_state=random_state, k_neighbors=k_neighbors, sampling_strategy=strategy),
        "borderline_smote": lambda: BorderlineSMOTE(
            random_state=random_state, k_neighbors=k_neighbors, sampling_strategy=strategy
        ),
        "svm_smote": lambda: SVMSMOTE(
            random_state=random_state, k_neighbors=k_neighbors, sampling_strategy=strategy
        ),
        "adasyn": lambda: ADASYN(random_state=random_state, n_neighbors=k_neighbors, sampling_strategy=strategy),
        "random_over": lambda: RandomOverSampler(random_state=random_state, sampling_strategy=strategy),
        "random_under": lambda: RandomUnderSampler(
            random_state=random_state, sampling_strategy=strategy if ratio < 1.0 else "auto"
        ),
    }
    builder = builders.get(method)
    return builder() if builder else None


def assemble_full_pipeline(
    dataset: Dataset,
    config: dict[str, Any],
    estimator: Any,
    *,
    task: str,
    feature_columns: list[str] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Preprocessing + optional resampling + estimator, ready to ``fit``.

    When a resampler is configured we build an *imblearn* pipeline, which only
    resamples during ``fit`` and leaves ``predict`` untouched.
    """
    preprocessor = build_preprocessor(
        dataset, config, task=task, feature_columns=feature_columns
    )
    resampler = build_resampler(config, random_state=random_state) if task == "classification" else None

    if resampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline  # type: ignore[import-not-found]

        # imblearn rejects a nested Pipeline as an intermediate step, so the
        # preprocessing stages are spliced in individually.
        steps = list(preprocessor.steps) + [("resample", resampler), ("model", estimator)]
        return ImbPipeline(steps)
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


# Step names that are not part of the feature-building chain.
_NON_FEATURE_STEPS = {"model", "resample"}


def transformer_steps(pipeline: Pipeline) -> list[tuple[str, Any]]:
    """The fitted steps that transform features, in order, excluding the estimator."""
    steps = getattr(pipeline, "steps", None)
    if not steps:
        return []
    chain: list[tuple[str, Any]] = []
    for name, step in steps:
        if name in _NON_FEATURE_STEPS or step is None or step == "passthrough":
            continue
        # A nested preprocessing Pipeline contributes its own steps.
        if name == "preprocess" and hasattr(step, "steps"):
            chain.extend((n, s) for n, s in step.steps if s is not None and s != "passthrough")
        else:
            chain.append((name, step))
    return chain


def transform_only(pipeline: Pipeline, X):  # noqa: N803
    """Run X through every preprocessing step, stopping before the estimator."""
    data = X
    for _, step in transformer_steps(pipeline):
        if hasattr(step, "transform"):
            data = step.transform(data)
    return data


def get_feature_names(pipeline: Pipeline, fallback: int = 0) -> list[str]:
    """Best-effort feature names after preprocessing, for plots and SHAP.

    Names are threaded through the chain: the ColumnTransformer produces the
    first set, and each later transformer maps them forward.  Any step that
    cannot report names degrades to positional placeholders instead of failing.
    """
    names: list[str] | None = None
    for _, step in transformer_steps(pipeline):
        if not hasattr(step, "get_feature_names_out"):
            names = None
            continue
        try:
            produced = step.get_feature_names_out(names) if names is not None else step.get_feature_names_out()
            names = [str(n) for n in produced]
        except Exception:
            try:
                names = [str(n) for n in step.get_feature_names_out()]
            except Exception:
                names = None
    if names:
        return names
    return [f"feature_{i}" for i in range(fallback)]


def describe_pipeline(config: dict[str, Any], dataset: Dataset | None = None) -> list[str]:
    """Human-readable summary of the configured steps, shown in the UI."""
    lines: list[str] = []
    if config.get("drop_columns"):
        lines.append(f"Drop columns: {', '.join(config['drop_columns'][:8])}")

    lines.append(f"Numeric missing values: {NUMERIC_IMPUTERS.get(config.get('numeric_impute'), '?')}")
    lines.append(f"Numeric scaling: {SCALER_LABELS.get(config.get('scaler'), '?')}")
    if config.get("log_transform"):
        lines.append(f"Log transform: {', '.join(config['log_transform'][:6])}")
    if int(config.get("polynomial_degree", 1)) > 1:
        kind = "interactions only" if config.get("polynomial_interaction_only") else "full"
        lines.append(f"Polynomial features: degree {config['polynomial_degree']} ({kind})")

    binning = config.get("binning", {})
    if binning.get("enabled"):
        lines.append(f"Binning: {binning.get('bins')} bins, {binning.get('strategy')}")

    lines.append(f"Categorical missing values: {CATEGORICAL_IMPUTERS.get(config.get('categorical_impute'), '?')}")
    lines.append(f"Categorical encoding: {ENCODERS.get(config.get('encoder'), '?')}")

    outliers = config.get("outliers", {})
    if outliers.get("method", "none") != "none":
        lines.append(f"Outliers: {OUTLIER_METHODS.get(outliers['method'])} -> {outliers.get('action')}")

    selection = config.get("feature_selection", {})
    if selection.get("method", "none") != "none":
        lines.append(f"Feature selection: {FEATURE_SELECTION.get(selection['method'])} (k={selection.get('k')})")

    dimensionality = config.get("dimensionality", {})
    if dimensionality.get("method", "none") != "none":
        lines.append(
            f"Dimensionality reduction: {DIM_REDUCTION.get(dimensionality['method'])} "
            f"-> {dimensionality.get('n_components')} components"
        )

    imbalance = config.get("imbalance", {})
    if imbalance.get("method", "none") != "none":
        lines.append(f"Class imbalance: {IMBALANCE_METHODS.get(imbalance['method'])}")

    text = config.get("text", {})
    if text.get("column"):
        lines.append(f"Text: {text['column']} -> {text.get('method')} ({text.get('max_features')} features)")

    return lines
