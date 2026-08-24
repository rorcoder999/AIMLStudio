"""Pre-built scenario templates.

A scenario bundles a dataset, a task, a preprocessing configuration, a short-list
of suggested models and a walkthrough.  Applying one puts the studio into a state
where pressing Train immediately produces a sensible result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from utils.config import DATASETS_DIR
from utils.state import AppState, Dataset, SplitConfig


@dataclass
class Scenario:
    key: str
    title: str
    summary: str
    task: str
    dataset_file: str | None
    target: str
    icon: str = "*"
    difficulty: str = "Beginner"
    suggested_models: list[str] = field(default_factory=list)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    split: dict[str, Any] = field(default_factory=dict)
    drop_columns: list[str] = field(default_factory=list)
    walkthrough: list[str] = field(default_factory=list)
    evaluation_focus: list[str] = field(default_factory=list)
    builder: Callable[[], pd.DataFrame] | None = None
    raster: dict[str, Any] | None = None       # set for scenarios loaded from a raster
    notes: str = ""

    @property
    def dataset_path(self) -> Path | None:
        return DATASETS_DIR / self.dataset_file if self.dataset_file else None


SCENARIOS: list[Scenario] = [
    Scenario(
        key="iris",
        title="Iris Classification",
        summary="The classic three-class flower problem. Small, clean and fast - the best place to start.",
        task="classification",
        dataset_file="iris.csv",
        target="species",
        icon="[1]",
        difficulty="Beginner",
        suggested_models=["logistic_regression", "svc", "random_forest_classifier", "knn_classifier"],
        preprocessing={"numeric_impute": "median", "scaler": "standard", "encoder": "onehot"},
        split={"test_size": 0.2, "stratify": True, "use_cv": True, "cv_folds": 5},
        walkthrough=[
            "150 flowers, four measurements each, three balanced species.",
            "Standardise the features - SVM and KNN both depend on distance.",
            "Every model here should clear 90% accuracy; anything lower means a configuration mistake.",
            "Read the confusion matrix: versicolor and virginica overlap, setosa never does.",
            "Turn on 5-fold cross-validation - with only 150 rows a single split is noisy.",
        ],
        evaluation_focus=["Confusion matrix", "Per-class precision/recall", "Cross-validation spread"],
    ),
    Scenario(
        key="housing",
        title="Housing Price Prediction",
        summary="Predict median house value from census districts. Regression with skewed features.",
        task="regression",
        dataset_file="california_housing.csv",
        target="median_house_value",
        icon="[2]",
        difficulty="Beginner",
        suggested_models=["ridge", "random_forest_regressor", "xgboost_regressor", "lightgbm_regressor"],
        preprocessing={
            "numeric_impute": "median",
            "scaler": "standard",
            "outliers": {"method": "iqr", "action": "clip", "threshold": 3.0, "contamination": 0.05},
        },
        split={"test_size": 0.2, "stratify": False},
        walkthrough=[
            "Each row is a census block: income, house age, rooms, location.",
            "Median income is the strongest single predictor - check the feature importance chart.",
            "Income and population are heavily skewed; clipping outliers at 3x IQR steadies linear models.",
            "Compare Ridge against a gradient-boosted model - the gap shows how much non-linearity matters.",
            "Inspect the residual plot: a funnel shape means the error grows with price.",
        ],
        evaluation_focus=["R2 and RMSE", "Residuals vs. fitted", "Feature importance"],
    ),
    Scenario(
        key="titanic",
        title="Titanic Survival",
        summary="Binary classification over mixed types with genuine missing values and categoricals.",
        task="classification",
        dataset_file="titanic.csv",
        target="Survived",
        icon="[3]",
        difficulty="Intermediate",
        suggested_models=["logistic_regression", "random_forest_classifier", "xgboost_classifier", "catboost_classifier"],
        preprocessing={
            "numeric_impute": "median",
            "categorical_impute": "most_frequent",
            "scaler": "standard",
            "encoder": "onehot",
        },
        drop_columns=["PassengerId", "Name", "Ticket", "Cabin"],
        split={"test_size": 0.2, "stratify": True},
        walkthrough=[
            "About 20% of ages are missing - the median imputer fills them without dropping rows.",
            "Name, Ticket and Cabin are identifiers, not signal; they are dropped for you.",
            "Sex and passenger class dominate. Check that the importance chart agrees.",
            "One-hot encode Sex and Embarked so linear models can use them.",
            "Try CatBoost too - it consumes the categoricals natively, without any encoding.",
        ],
        evaluation_focus=["ROC-AUC", "Confusion matrix", "Feature importance", "SHAP explanations"],
    ),
    Scenario(
        key="digits",
        title="Handwritten Digit Recognition",
        summary="64-pixel images of digits 0-9. Compare classical ML against a neural network.",
        task="classification",
        dataset_file="digits.csv",
        target="digit",
        icon="[4]",
        difficulty="Intermediate",
        suggested_models=["svc", "random_forest_classifier", "keras_cnn_classifier", "mlp_classifier"],
        preprocessing={"numeric_impute": "mean", "scaler": "minmax", "encoder": "onehot"},
        split={"test_size": 0.25, "stratify": True},
        walkthrough=[
            "1,797 images, each an 8x8 grid flattened into 64 pixel columns.",
            "Pixels already share a scale, so min-max normalisation is all that is needed.",
            "An RBF SVM is a very strong baseline here - typically above 98%.",
            "The CNN reshapes the 64 columns back into 8x8 automatically (TensorFlow required).",
            "The confusion matrix shows the classic 3/8 and 4/9 mix-ups.",
        ],
        evaluation_focus=["Accuracy", "Confusion matrix (10x10)", "Per-class recall"],
        notes="CNN and other Keras architectures need TensorFlow; without it the dense network "
              "falls back to scikit-learn's MLP.",
    ),
    Scenario(
        key="stock",
        title="Stock Price Time-Series",
        summary="Forecast the next close from lagged prices and rolling statistics.",
        task="regression",
        dataset_file="stock_prices.csv",
        target="close",
        icon="[5]",
        difficulty="Advanced",
        suggested_models=["ridge", "lightgbm_regressor", "keras_lstm_regressor", "random_forest_regressor"],
        preprocessing={
            "numeric_impute": "ffill",
            "scaler": "standard",
            "timeseries": {
                "enabled": True,
                "lags": [1, 2, 3, 5, 10],
                "rolling": [5, 20],
                "difference": 0,
                "horizon": 1,
                "exogenous": [],
                "decompose": True,
            },
        },
        drop_columns=["open", "high", "low", "returns", "volume"],
        split={"test_size": 0.2, "time_based": True, "stratify": False,
               "cv_method": "timeseries", "cv_folds": 5},
        walkthrough=[
            "1,200 business days of synthetic OHLCV data with volatility clustering.",
            "The split is chronological - shuffling a time series leaks the future into training.",
            "Features are lags and rolling statistics of past closes; the window is shifted before use.",
            "Same-day open/high/low are dropped. Keeping them gives a fake R2 near 1.0 - that is "
            "leakage, not forecasting.",
            "A naive lag-1 model is hard to beat. Compare R2 against 'predict yesterday's close'.",
            "Use TimeSeriesSplit for cross-validation, never plain K-Fold.",
        ],
        evaluation_focus=["RMSE and MAE", "Actual vs. predicted over time", "Residual autocorrelation"],
        notes="Financial series are close to a random walk. Strong in-sample R2 usually means leakage, "
              "not skill - this scenario is a modelling exercise, not investment guidance.",
    ),
    Scenario(
        key="customers",
        title="Customer Segmentation",
        summary="Unsupervised clustering of e-commerce purchase behaviour into marketable segments.",
        task="clustering",
        dataset_file="ecommerce_customers.csv",
        target="",
        icon="[6]",
        difficulty="Intermediate",
        suggested_models=["kmeans", "gaussian_mixture", "agglomerative", "dbscan"],
        preprocessing={
            "numeric_impute": "median",
            "scaler": "standard",
            "dimensionality": {"method": "pca", "n_components": 2},
        },
        drop_columns=["customer_id", "true_segment"],
        split={"test_size": 0.2, "stratify": False},
        walkthrough=[
            "Recency, frequency and monetary value - the classic RFM framing.",
            "Scaling is essential: spend runs to thousands while frequency stays under 30.",
            "Four latent segments were used to generate the data. Can K-Means recover them?",
            "Use the silhouette score to pick k, not the inertia elbow alone.",
            "'true_segment' is dropped from training, so you can check the clusters against it afterwards.",
        ],
        evaluation_focus=["Silhouette score", "Davies-Bouldin index", "Cluster scatter (PCA)"],
    ),
    Scenario(
        key="sentiment",
        title="Sentiment Analysis",
        summary="Classify product reviews as positive, negative or neutral from raw text.",
        task="classification",
        dataset_file="product_reviews.csv",
        target="sentiment",
        icon="[7]",
        difficulty="Intermediate",
        suggested_models=["logistic_regression", "multinomial_nb", "svc", "random_forest_classifier"],
        preprocessing={
            "numeric_impute": "median",
            "scaler": "none",
            "encoder": "onehot",
            "text": {"column": "review_text", "method": "tfidf", "max_features": 3000, "ngram_max": 2},
        },
        drop_columns=["rating"],
        split={"test_size": 0.25, "stratify": True},
        walkthrough=[
            "1,400 reviews across three sentiment classes.",
            "TF-IDF with unigrams and bigrams turns the text into 3,000 numeric features.",
            "'rating' is dropped - it gives the answer away and would inflate your score.",
            "Multinomial Naive Bayes needs non-negative inputs, so leave scaling off.",
            "Feature importance reveals the words the model keyed on - a good sanity check.",
        ],
        evaluation_focus=["F1 (macro)", "Confusion matrix", "Most predictive terms"],
    ),
    Scenario(
        key="medical",
        title="Medical Diagnosis (Imbalanced)",
        summary="Screening data where only 7% of patients are positive. Threshold tuning matters more than accuracy.",
        task="classification",
        dataset_file="medical_diagnosis.csv",
        target="diagnosis",
        icon="[8]",
        difficulty="Advanced",
        suggested_models=["logistic_regression", "lightgbm_classifier", "random_forest_classifier", "xgboost_classifier"],
        preprocessing={
            "numeric_impute": "median",
            "scaler": "standard",
            "imbalance": {"method": "smote", "ratio": 1.0, "k_neighbors": 5},
        },
        drop_columns=["patient_id"],
        split={"test_size": 0.25, "stratify": True},
        walkthrough=[
            "2,000 patients, roughly 7% positive - accuracy is a trap here.",
            "Predicting 'negative' every time scores 93% accuracy and is completely useless.",
            "Judge with PR-AUC, recall and F1 instead, and read the confusion matrix.",
            "SMOTE is applied inside the pipeline, so it only ever touches the training fold.",
            "Use the threshold sweep: a screening test should favour recall over precision.",
        ],
        evaluation_focus=["PR-AUC", "Recall at the chosen threshold", "Threshold sweep", "Confusion matrix"],
        notes="Synthetic data for teaching imbalanced-classification technique. Not a clinical tool.",
    ),
    Scenario(
        key="landcover",
        title="Satellite Land Cover",
        summary="Classify every pixel of a 6-band GeoTIFF scene into water, forest, grassland, "
                "bare soil or built-up.",
        task="classification",
        dataset_file=None,                       # loaded from the raster, not a CSV
        target="label",
        icon="[9]",
        difficulty="Advanced",
        suggested_models=["random_forest_classifier", "lightgbm_classifier",
                          "xgboost_classifier", "logistic_regression"],
        preprocessing={
            "numeric_impute": "median",
            "scaler": "standard",
            "encoder": "onehot",
        },
        split={"test_size": 0.25, "stratify": True},
        walkthrough=[
            "A 256x256 six-band scene (blue, green, red, NIR, SWIR1, SWIR2) with a matching "
            "label raster, written as float32 GeoTIFF with a CRS and a nodata corner.",
            "Each pixel becomes one training row and each band one feature - this is how land "
            "cover classification is normally done, and it fits the tabular pipeline exactly.",
            "NDVI and NDWI are computed from the band maths, not learned. Check the values: "
            "forest sits near +0.83, water near -0.40.",
            "Nodata pixels are masked and dropped, so the blank corner never reaches the model.",
            "The scene has 65,536 pixels; a real Landsat scene has ~58 million, which is why the "
            "loader samples rather than loading everything.",
            "Neighbouring pixels are spatially correlated, so a random split leaks a little. "
            "Treat the accuracy as optimistic compared with a held-out region.",
        ],
        evaluation_focus=["Per-class recall", "Confusion matrix", "Band and index importance"],
        raster={
            "scene": "landcover_scene.tif",
            "labels": "landcover_labels.tif",
            "preset": "Sentinel-2 (6 band)",
            "indices": ["ndvi", "ndwi", "ndbi", "savi"],
            "max_pixels": 40_000,
        },
        notes="Synthetic imagery built from realistic per-class spectral signatures, so it stays "
              "fully offline. Requires rasterio; install with 'pip install rasterio'.",
    ),
    Scenario(
        key="custom",
        title="Custom Scenario",
        summary="Start from your own data. Upload a file, pick a target and build the pipeline yourself.",
        task="classification",
        dataset_file=None,
        target="",
        icon="[+]",
        difficulty="Any",
        suggested_models=[],
        walkthrough=[
            "Go to Data and load a CSV, Excel, JSON, Parquet file or a folder of images.",
            "Check the inferred column types and pick your target column.",
            "Build the preprocessing pipeline - the suggestions panel points at the real problems.",
            "Choose a model, or let AutoML rank a short-list for you.",
            "Train, compare, then export the winner as a .pkl or save the whole project as .aiml.",
        ],
        evaluation_focus=["Whatever fits your task"],
    ),
]

SCENARIOS_BY_KEY = {scenario.key: scenario for scenario in SCENARIOS}


def get_scenario(key: str) -> Scenario:
    if key not in SCENARIOS_BY_KEY:
        raise KeyError(f"Unknown scenario '{key}'")
    return SCENARIOS_BY_KEY[key]


def apply_scenario(state: AppState, key: str) -> dict[str, Any]:
    """Load a scenario's data and configuration into the application state.

    Returns a report with the scenario, any warnings and the loaded row count.
    """
    from dataio.loaders import LoadError, infer_feature_types, load_any
    from scenarios import datasets_builder

    scenario = get_scenario(key)
    report: dict[str, Any] = {"scenario": scenario, "warnings": [], "rows": 0}

    state.scenario = scenario.key
    state.task = scenario.task

    # Preprocessing: start from defaults, then layer the scenario's overrides.
    from utils.state import default_preprocessing

    config = default_preprocessing(state.settings)
    for name, value in scenario.preprocessing.items():
        if isinstance(value, dict) and isinstance(config.get(name), dict):
            config[name].update(value)
        else:
            config[name] = value
    config["drop_columns"] = list(scenario.drop_columns)
    state.preprocessing = config

    split = SplitConfig(
        test_size=state.settings.default_test_size,
        cv_folds=state.settings.default_cv_folds,
        random_state=state.settings.random_seed,
    )
    for name, value in scenario.split.items():
        if hasattr(split, name):
            setattr(split, name, value)
    state.split = split

    if scenario.suggested_models:
        from models import registry

        available = [k for k in scenario.suggested_models if _model_available(k)]
        if available:
            state.selected_model = available[0]
            state.model_params = registry.get(available[0]).defaults()
        missing = [k for k in scenario.suggested_models if k not in available]
        if missing:
            report["warnings"].append(
                f"{len(missing)} suggested model(s) need optional libraries and are unavailable."
            )

    if scenario.raster is not None:
        _apply_raster_scenario(state, scenario, report)
        return report

    if scenario.dataset_file is None:
        state.clear_dataset()
        return report

    path = scenario.dataset_path
    assert path is not None
    if not path.exists():
        datasets_builder.build_all()
    if not path.exists():
        raise FileNotFoundError(
            f"The sample dataset '{scenario.dataset_file}' is missing and could not be generated."
        )

    try:
        dataset = load_any(path)
    except LoadError as exc:
        raise FileNotFoundError(str(exc)) from exc

    dataset.name = scenario.title
    dataset.notes = scenario.summary
    if scenario.key == "stock":
        dataset.kind = "timeseries"
        if "date" in dataset.frame.columns:
            dataset.frame["date"] = pd.to_datetime(dataset.frame["date"], errors="coerce")
            dataset.datetime_column = "date"
            dataset.feature_types = infer_feature_types(dataset.frame)
    dataset.target = scenario.target or None

    state.set_dataset(dataset, publish=False)
    report["rows"] = dataset.n_rows
    return report


def _apply_raster_scenario(state: AppState, scenario: Scenario, report: dict[str, Any]) -> None:
    """Load a scenario whose data lives in a GeoTIFF rather than a CSV."""
    from utils import optional

    if not (optional.has("rasterio") or optional.has("tifffile")):
        raise FileNotFoundError(
            "This scenario reads a multi-band GeoTIFF, which needs rasterio.\n\n"
            "Install with:  pip install rasterio"
        )

    from dataio.raster import BAND_PRESETS, RasterError, load_raster_pixels
    from scenarios import datasets_builder

    config = scenario.raster or {}
    scene = DATASETS_DIR / str(config.get("scene"))
    labels = DATASETS_DIR / str(config.get("labels")) if config.get("labels") else None

    if not scene.exists() or (labels is not None and not labels.exists()):
        datasets_builder.build_landcover_raster()
    if not scene.exists():
        raise FileNotFoundError(
            f"The sample scene '{scene.name}' is missing and could not be generated."
        )

    try:
        dataset = load_raster_pixels(
            scene,
            label_path=labels,
            band_map=BAND_PRESETS.get(str(config.get("preset")), {}),
            indices=config.get("indices", []),
            max_pixels=int(config.get("max_pixels", 40_000)),
        )
    except RasterError as exc:
        raise FileNotFoundError(str(exc)) from exc

    dataset.name = scenario.title
    dataset.notes = f"{scenario.summary}  ({dataset.notes})"
    state.set_dataset(dataset, publish=False)
    report["rows"] = dataset.n_rows


def _model_available(key: str) -> bool:
    from models import registry

    try:
        return registry.get(key).available
    except KeyError:
        return False


def scenario_summary_rows() -> list[dict[str, Any]]:
    """Table rows for the scenario picker."""
    return [
        {
            "Scenario": s.title,
            "Task": s.task.capitalize(),
            "Level": s.difficulty,
            "Target": s.target or "-",
            "Summary": s.summary,
        }
        for s in SCENARIOS
    ]
