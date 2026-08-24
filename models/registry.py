"""Declarative catalogue of every model the studio can train.

Each :class:`ModelSpec` carries the hyperparameters it exposes, which drives
three things at once: the dynamic form in the Hyperparameters page, the search
space used by grid/random/Bayesian tuning, and the estimator factory itself.
Adding a model here is enough to make it appear everywhere in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from utils import optional

TASKS = {
    "regression": "Regression",
    "classification": "Classification",
    "clustering": "Clustering",
    "dimensionality": "Dimensionality Reduction",
    "deep": "Deep Learning",
}


@dataclass
class ParamSpec:
    """One tunable hyperparameter, rendered as a slider, spinbox or dropdown."""

    name: str
    label: str
    kind: str                                   # int | float | choice | bool
    default: Any
    low: float | None = None
    high: float | None = None
    step: float | None = None
    choices: list[Any] = field(default_factory=list)
    log_scale: bool = False
    help: str = ""
    advanced: bool = False

    def clamp(self, value: Any) -> Any:
        """Coerce a UI value into the declared type and range."""
        try:
            if self.kind == "int":
                number = int(round(float(value)))
                if self.low is not None:
                    number = max(int(self.low), number)
                if self.high is not None:
                    number = min(int(self.high), number)
                return number
            if self.kind == "float":
                number = float(value)
                if self.low is not None:
                    number = max(float(self.low), number)
                if self.high is not None:
                    number = min(float(self.high), number)
                return number
            if self.kind == "bool":
                if isinstance(value, str):
                    return value.strip().lower() in {"1", "true", "yes", "on"}
                return bool(value)
            if self.kind == "choice":
                if value in self.choices:
                    return value
                for choice in self.choices:  # tolerate string round-trips from the UI
                    if str(choice) == str(value):
                        return choice
                return self.default
        except (TypeError, ValueError):
            return self.default
        return value

    def grid_values(self, points: int = 3) -> list[Any]:
        """A small, sensible set of values for grid search."""
        if self.kind == "choice":
            return list(self.choices)[:4]
        if self.kind == "bool":
            return [True, False]
        if self.low is None or self.high is None:
            return [self.default]
        if self.log_scale:
            values = np.geomspace(max(self.low, 1e-6), self.high, points)
        else:
            values = np.linspace(self.low, self.high, points)
        if self.kind == "int":
            return sorted({int(round(v)) for v in values})
        return [round(float(v), 6) for v in values]

    def sample(self, rng: np.random.Generator) -> Any:
        """Draw one random value, used by random search."""
        if self.kind == "choice":
            return self.choices[int(rng.integers(len(self.choices)))] if self.choices else self.default
        if self.kind == "bool":
            return bool(rng.integers(2))
        if self.low is None or self.high is None:
            return self.default
        if self.log_scale:
            value = float(np.exp(rng.uniform(np.log(max(self.low, 1e-6)), np.log(self.high))))
        else:
            value = float(rng.uniform(self.low, self.high))
        return int(round(value)) if self.kind == "int" else round(value, 6)


@dataclass
class ModelSpec:
    key: str
    label: str
    task: str
    family: str
    builder: Callable[[dict[str, Any], dict[str, Any]], Any]
    params: list[ParamSpec] = field(default_factory=list)
    requires: str | None = None                 # optional-dependency key
    supports_proba: bool = False
    supports_importance: bool = False
    supports_early_stopping: bool = False
    handles_categorical: bool = False
    description: str = ""
    speed: str = "medium"                       # fast | medium | slow
    tunable: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.requires is None or optional.has(self.requires)

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else optional.missing_reason(self.requires or "")

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def param(self, name: str) -> ParamSpec | None:
        return next((p for p in self.params if p.name == name), None)

    def coerce(self, values: dict[str, Any]) -> dict[str, Any]:
        """Filter and clamp a raw dict of UI values into valid hyperparameters."""
        result = self.defaults()
        for spec in self.params:
            if spec.name in values:
                result[spec.name] = spec.clamp(values[spec.name])
        return result

    def build(self, values: dict[str, Any] | None = None, context: dict[str, Any] | None = None) -> Any:
        if not self.available:
            raise optional.MissingDependency(optional.DEPENDENCIES[self.requires])  # type: ignore[index]
        return self.builder(self.coerce(values or {}), context or {})

    def tunable_params(self) -> list[ParamSpec]:
        """Parameters offered in the tuning UI, in a sensible default order."""
        if self.tunable:
            ordered = [self.param(n) for n in self.tunable]
            return [p for p in ordered if p is not None]
        return [p for p in self.params if p.kind in {"int", "float", "choice"} and not p.advanced][:5]


_REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> ModelSpec:
    _REGISTRY[spec.key] = spec
    return spec


def get(key: str) -> ModelSpec:
    if key not in _REGISTRY:
        raise KeyError(f"Unknown model '{key}'")
    return _REGISTRY[key]


def all_models() -> list[ModelSpec]:
    return list(_REGISTRY.values())


def models_for_task(task: str, *, include_unavailable: bool = True) -> list[ModelSpec]:
    models = [m for m in _REGISTRY.values() if m.task == task]
    if not include_unavailable:
        models = [m for m in models if m.available]
    return sorted(models, key=lambda m: (m.family, m.label))


def families(task: str) -> dict[str, list[ModelSpec]]:
    grouped: dict[str, list[ModelSpec]] = {}
    for model in models_for_task(task):
        grouped.setdefault(model.family, []).append(model)
    return grouped


def _seed(context: dict[str, Any]) -> int:
    return int(context.get("random_state", 42))


def _jobs(context: dict[str, Any]) -> int:
    return int(context.get("n_jobs", -1))


def _class_weight(context: dict[str, Any]) -> Any:
    return "balanced" if context.get("class_weight") else None


# =============================================================== REGRESSION ===
def _linear_regression(p, c):
    from sklearn.linear_model import LinearRegression

    return LinearRegression(fit_intercept=p["fit_intercept"], n_jobs=_jobs(c))


register(
    ModelSpec(
        key="linear_regression",
        label="Linear Regression",
        task="regression",
        family="Linear",
        builder=_linear_regression,
        params=[ParamSpec("fit_intercept", "Fit intercept", "bool", True)],
        supports_importance=True,
        speed="fast",
        description="Ordinary least squares. Fast, interpretable, a good baseline.",
    )
)


def _ridge(p, c):
    from sklearn.linear_model import Ridge

    return Ridge(alpha=p["alpha"], solver=p["solver"], random_state=_seed(c))


register(
    ModelSpec(
        key="ridge",
        label="Ridge Regression",
        task="regression",
        family="Linear",
        builder=_ridge,
        params=[
            ParamSpec("alpha", "Alpha (L2)", "float", 1.0, 1e-4, 100.0, log_scale=True,
                      help="Higher values shrink coefficients harder."),
            ParamSpec("solver", "Solver", "choice", "auto",
                      choices=["auto", "svd", "cholesky", "lsqr", "saga"], advanced=True),
        ],
        supports_importance=True,
        speed="fast",
        tunable=["alpha"],
        description="Least squares with L2 regularisation; handles collinear features well.",
    )
)


def _lasso(p, c):
    from sklearn.linear_model import Lasso

    return Lasso(alpha=p["alpha"], max_iter=p["max_iter"], random_state=_seed(c))


register(
    ModelSpec(
        key="lasso",
        label="Lasso Regression",
        task="regression",
        family="Linear",
        builder=_lasso,
        params=[
            ParamSpec("alpha", "Alpha (L1)", "float", 0.1, 1e-4, 10.0, log_scale=True),
            ParamSpec("max_iter", "Max iterations", "int", 2000, 200, 20000, step=100, advanced=True),
        ],
        supports_importance=True,
        speed="fast",
        tunable=["alpha"],
        description="L1 regularisation drives weak coefficients to exactly zero.",
    )
)


def _elasticnet(p, c):
    from sklearn.linear_model import ElasticNet

    return ElasticNet(
        alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=p["max_iter"], random_state=_seed(c)
    )


register(
    ModelSpec(
        key="elasticnet",
        label="ElasticNet",
        task="regression",
        family="Linear",
        builder=_elasticnet,
        params=[
            ParamSpec("alpha", "Alpha", "float", 0.1, 1e-4, 10.0, log_scale=True),
            ParamSpec("l1_ratio", "L1 ratio", "float", 0.5, 0.0, 1.0, step=0.05,
                      help="0 = pure ridge, 1 = pure lasso."),
            ParamSpec("max_iter", "Max iterations", "int", 2000, 200, 20000, step=100, advanced=True),
        ],
        supports_importance=True,
        speed="fast",
        tunable=["alpha", "l1_ratio"],
        description="Blends L1 and L2 penalties.",
    )
)


def _svr(p, c):
    from sklearn.svm import SVR

    return SVR(kernel=p["kernel"], C=p["C"], epsilon=p["epsilon"], gamma=p["gamma"], degree=p["degree"])


register(
    ModelSpec(
        key="svr",
        label="Support Vector Regression",
        task="regression",
        family="Kernel",
        builder=_svr,
        params=[
            ParamSpec("kernel", "Kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]),
            ParamSpec("C", "C (regularisation)", "float", 1.0, 0.01, 1000.0, log_scale=True),
            ParamSpec("epsilon", "Epsilon tube", "float", 0.1, 0.001, 1.0, log_scale=True),
            ParamSpec("gamma", "Gamma", "choice", "scale", choices=["scale", "auto"]),
            ParamSpec("degree", "Poly degree", "int", 3, 2, 6, advanced=True),
        ],
        speed="slow",
        tunable=["C", "epsilon", "kernel"],
        description="Kernel SVM for regression. Scale your features first.",
    )
)


def _random_forest_regressor(p, c):
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(
        n_estimators=p["n_estimators"],
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        random_state=_seed(c),
        n_jobs=_jobs(c),
    )


_FOREST_PARAMS = [
    ParamSpec("n_estimators", "Trees", "int", 200, 10, 1000, step=10),
    ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 50),
    ParamSpec("min_samples_split", "Min samples to split", "int", 2, 2, 50),
    ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50),
    ParamSpec("max_features", "Max features", "choice", "sqrt", choices=["sqrt", "log2", None]),
]

register(
    ModelSpec(
        key="random_forest_regressor",
        label="Random Forest",
        task="regression",
        family="Ensemble",
        builder=_random_forest_regressor,
        params=list(_FOREST_PARAMS),
        supports_importance=True,
        speed="medium",
        tunable=["n_estimators", "max_depth", "min_samples_leaf"],
        description="Bagged decision trees. Robust with almost no tuning.",
    )
)


def _gradient_boosting_regressor(p, c):
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        subsample=p["subsample"],
        min_samples_leaf=p["min_samples_leaf"],
        random_state=_seed(c),
    )


_BOOST_PARAMS = [
    ParamSpec("n_estimators", "Boosting rounds", "int", 200, 10, 2000, step=10),
    ParamSpec("learning_rate", "Learning rate", "float", 0.1, 0.001, 1.0, log_scale=True),
    ParamSpec("max_depth", "Max depth", "int", 3, 1, 15),
    ParamSpec("subsample", "Subsample", "float", 1.0, 0.3, 1.0, step=0.05),
    ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50, advanced=True),
]

register(
    ModelSpec(
        key="gradient_boosting_regressor",
        label="Gradient Boosting",
        task="regression",
        family="Ensemble",
        builder=_gradient_boosting_regressor,
        params=list(_BOOST_PARAMS),
        supports_importance=True,
        speed="medium",
        tunable=["n_estimators", "learning_rate", "max_depth"],
        description="Sequential boosted trees from scikit-learn.",
    )
)


def _extra_trees_regressor(p, c):
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(
        n_estimators=p["n_estimators"],
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        random_state=_seed(c),
        n_jobs=_jobs(c),
    )


register(
    ModelSpec(
        key="extra_trees_regressor",
        label="Extra Trees",
        task="regression",
        family="Ensemble",
        builder=_extra_trees_regressor,
        params=[
            ParamSpec("n_estimators", "Trees", "int", 200, 10, 1000, step=10),
            ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 50),
            ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50),
        ],
        supports_importance=True,
        speed="medium",
        description="Extremely randomised trees; faster and lower variance than a forest.",
    )
)


def _xgb_regressor(p, c):
    xgboost = optional.require("xgboost")

    return xgboost.XGBRegressor(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"],
        reg_lambda=p["reg_lambda"],
        min_child_weight=p["min_child_weight"],
        random_state=_seed(c),
        n_jobs=_jobs(c),
        tree_method="hist",
        device="cuda" if c.get("use_gpu") else "cpu",
        verbosity=0,
    )


_XGB_PARAMS = [
    ParamSpec("n_estimators", "Boosting rounds", "int", 300, 10, 3000, step=10),
    ParamSpec("learning_rate", "Learning rate", "float", 0.1, 0.001, 1.0, log_scale=True),
    ParamSpec("max_depth", "Max depth", "int", 6, 1, 20),
    ParamSpec("subsample", "Row subsample", "float", 0.9, 0.3, 1.0, step=0.05),
    ParamSpec("colsample_bytree", "Column subsample", "float", 0.9, 0.3, 1.0, step=0.05),
    ParamSpec("min_child_weight", "Min child weight", "float", 1.0, 0.0, 20.0, step=0.5, advanced=True),
    ParamSpec("reg_alpha", "L1 (alpha)", "float", 0.0, 0.0, 10.0, step=0.1, advanced=True),
    ParamSpec("reg_lambda", "L2 (lambda)", "float", 1.0, 0.0, 20.0, step=0.1, advanced=True),
]

register(
    ModelSpec(
        key="xgboost_regressor",
        label="XGBoost",
        task="regression",
        family="Boosting",
        builder=_xgb_regressor,
        params=list(_XGB_PARAMS),
        requires="xgboost",
        supports_importance=True,
        supports_early_stopping=True,
        speed="medium",
        tunable=["n_estimators", "learning_rate", "max_depth", "subsample"],
        description="Gradient boosting with strong regularisation. Usually the one to beat.",
    )
)


def _lgbm_regressor(p, c):
    lightgbm = optional.require("lightgbm")

    return lightgbm.LGBMRegressor(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"],
        max_depth=-1 if p["max_depth"] == 0 else p["max_depth"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"],
        reg_lambda=p["reg_lambda"],
        min_child_samples=p["min_child_samples"],
        random_state=_seed(c),
        n_jobs=_jobs(c),
        verbose=-1,
    )


_LGBM_PARAMS = [
    ParamSpec("n_estimators", "Boosting rounds", "int", 300, 10, 3000, step=10),
    ParamSpec("learning_rate", "Learning rate", "float", 0.1, 0.001, 1.0, log_scale=True),
    ParamSpec("num_leaves", "Num leaves", "int", 31, 4, 512),
    ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 30),
    ParamSpec("subsample", "Row subsample", "float", 1.0, 0.3, 1.0, step=0.05),
    ParamSpec("colsample_bytree", "Column subsample", "float", 1.0, 0.3, 1.0, step=0.05),
    ParamSpec("min_child_samples", "Min samples per leaf", "int", 20, 1, 200, advanced=True),
    ParamSpec("reg_alpha", "L1 (alpha)", "float", 0.0, 0.0, 10.0, step=0.1, advanced=True),
    ParamSpec("reg_lambda", "L2 (lambda)", "float", 0.0, 0.0, 20.0, step=0.1, advanced=True),
]

register(
    ModelSpec(
        key="lightgbm_regressor",
        label="LightGBM",
        task="regression",
        family="Boosting",
        builder=_lgbm_regressor,
        params=list(_LGBM_PARAMS),
        requires="lightgbm",
        supports_importance=True,
        supports_early_stopping=True,
        speed="fast",
        tunable=["n_estimators", "learning_rate", "num_leaves"],
        description="Leaf-wise boosting. Very fast on wide or large datasets.",
    )
)


def _catboost_regressor(p, c):
    catboost = optional.require("catboost")

    return catboost.CatBoostRegressor(
        iterations=p["iterations"],
        learning_rate=p["learning_rate"],
        depth=p["depth"],
        l2_leaf_reg=p["l2_leaf_reg"],
        random_seed=_seed(c),
        verbose=False,
        allow_writing_files=False,
        task_type="GPU" if c.get("use_gpu") else "CPU",
    )


_CATBOOST_PARAMS = [
    ParamSpec("iterations", "Iterations", "int", 300, 10, 3000, step=10),
    ParamSpec("learning_rate", "Learning rate", "float", 0.1, 0.001, 1.0, log_scale=True),
    ParamSpec("depth", "Depth", "int", 6, 1, 12),
    ParamSpec("l2_leaf_reg", "L2 leaf regularisation", "float", 3.0, 0.1, 30.0, step=0.1),
]

register(
    ModelSpec(
        key="catboost_regressor",
        label="CatBoost",
        task="regression",
        family="Boosting",
        builder=_catboost_regressor,
        params=list(_CATBOOST_PARAMS),
        requires="catboost",
        supports_importance=True,
        supports_early_stopping=True,
        speed="medium",
        tunable=["iterations", "learning_rate", "depth"],
        description="Ordered boosting; excellent defaults and native categorical support.",
    )
)


def _knn_regressor(p, c):
    from sklearn.neighbors import KNeighborsRegressor

    return KNeighborsRegressor(
        n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"], n_jobs=_jobs(c)
    )


_KNN_PARAMS = [
    ParamSpec("n_neighbors", "Neighbours (k)", "int", 5, 1, 100),
    ParamSpec("weights", "Weighting", "choice", "uniform", choices=["uniform", "distance"]),
    ParamSpec("p", "Distance metric", "choice", 2, choices=[1, 2],
              help="1 = Manhattan, 2 = Euclidean."),
]

register(
    ModelSpec(
        key="knn_regressor",
        label="K-Nearest Neighbours",
        task="regression",
        family="Instance-based",
        builder=_knn_regressor,
        params=list(_KNN_PARAMS),
        speed="fast",
        description="Averages the k closest training points. Needs scaled features.",
    )
)


def _decision_tree_regressor(p, c):
    from sklearn.tree import DecisionTreeRegressor

    return DecisionTreeRegressor(
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="decision_tree_regressor",
        label="Decision Tree",
        task="regression",
        family="Tree",
        builder=_decision_tree_regressor,
        params=[
            ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 50),
            ParamSpec("min_samples_split", "Min samples to split", "int", 2, 2, 50),
            ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50),
        ],
        supports_importance=True,
        speed="fast",
        description="A single interpretable tree.",
    )
)


def _mlp_regressor(p, c):
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(
        hidden_layer_sizes=_parse_layers(p["hidden_layers"]),
        activation=p["activation"],
        alpha=p["alpha"],
        learning_rate_init=p["learning_rate_init"],
        max_iter=p["max_iter"],
        early_stopping=p["early_stopping"],
        n_iter_no_change=10,
        random_state=_seed(c),
    )


_MLP_PARAMS = [
    ParamSpec("hidden_layers", "Hidden layers", "choice", "100",
              choices=["50", "100", "100,50", "200,100", "256,128,64"],
              help="Comma-separated neuron counts."),
    ParamSpec("activation", "Activation", "choice", "relu", choices=["relu", "tanh", "logistic"]),
    ParamSpec("alpha", "L2 penalty", "float", 1e-4, 1e-7, 1.0, log_scale=True),
    ParamSpec("learning_rate_init", "Learning rate", "float", 1e-3, 1e-5, 0.1, log_scale=True),
    ParamSpec("max_iter", "Max epochs", "int", 300, 20, 2000, step=10),
    ParamSpec("early_stopping", "Early stopping", "bool", True),
]

register(
    ModelSpec(
        key="mlp_regressor",
        label="Neural Network (MLP)",
        task="regression",
        family="Neural",
        builder=_mlp_regressor,
        params=list(_MLP_PARAMS),
        supports_early_stopping=True,
        speed="medium",
        tunable=["hidden_layers", "alpha", "learning_rate_init"],
        description="Fully connected network via scikit-learn. Scale your features.",
    )
)


# =========================================================== CLASSIFICATION ===
def _logistic_regression(p, c):
    from sklearn.linear_model import LogisticRegression

    solver = p["solver"]
    penalty = p["penalty"]
    # Not every solver supports every penalty; fall back to a compatible pair.
    if penalty == "l1" and solver not in {"liblinear", "saga"}:
        solver = "liblinear"
    if penalty == "elasticnet":
        solver = "saga"

    common = dict(
        C=p["C"],
        solver=solver,
        max_iter=p["max_iter"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
    )
    if _sklearn_at_least(1, 8):
        # 'penalty' is deprecated from 1.8; the mixing ratio now carries the meaning.
        ratio = {"l2": 0.0, "l1": 1.0, "elasticnet": float(p["l1_ratio"]), None: 0.0}[penalty]
        if penalty is None:
            common["C"] = np.inf
        return LogisticRegression(l1_ratio=ratio, **common)
    return LogisticRegression(
        penalty=penalty, l1_ratio=p["l1_ratio"] if penalty == "elasticnet" else None, **common
    )


def _sklearn_at_least(major: int, minor: int) -> bool:
    import sklearn

    try:
        parts = [int(x) for x in sklearn.__version__.split(".")[:2]]
    except ValueError:
        return False
    return (parts[0], parts[1]) >= (major, minor)


register(
    ModelSpec(
        key="logistic_regression",
        label="Logistic Regression",
        task="classification",
        family="Linear",
        builder=_logistic_regression,
        params=[
            ParamSpec("C", "C (inverse regularisation)", "float", 1.0, 1e-4, 1000.0, log_scale=True),
            ParamSpec("penalty", "Penalty", "choice", "l2", choices=["l2", "l1", "elasticnet", None]),
            ParamSpec("solver", "Solver", "choice", "lbfgs",
                      choices=["lbfgs", "liblinear", "saga", "newton-cg"], advanced=True),
            ParamSpec("l1_ratio", "L1 ratio (elasticnet)", "float", 0.5, 0.0, 1.0, step=0.05, advanced=True),
            ParamSpec("max_iter", "Max iterations", "int", 1000, 100, 10000, step=100, advanced=True),
        ],
        supports_proba=True,
        supports_importance=True,
        speed="fast",
        tunable=["C", "penalty"],
        description="Linear classifier with calibrated probabilities. Strong baseline.",
    )
)


def _svc(p, c):
    from sklearn.svm import SVC

    return SVC(
        kernel=p["kernel"],
        C=p["C"],
        gamma=p["gamma"],
        degree=p["degree"],
        probability=p["probability"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="svc",
        label="Support Vector Machine",
        task="classification",
        family="Kernel",
        builder=_svc,
        params=[
            ParamSpec("kernel", "Kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]),
            ParamSpec("C", "C (regularisation)", "float", 1.0, 0.01, 1000.0, log_scale=True),
            ParamSpec("gamma", "Gamma", "choice", "scale", choices=["scale", "auto"]),
            ParamSpec("degree", "Poly degree", "int", 3, 2, 6, advanced=True),
            ParamSpec("probability", "Estimate probabilities", "bool", True,
                      help="Needed for ROC curves; makes fitting noticeably slower."),
        ],
        supports_proba=True,
        speed="slow",
        tunable=["C", "kernel", "gamma"],
        description="libsvm kernel machine. Excellent on small, scaled datasets.",
    )
)


def _decision_tree_classifier(p, c):
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(
        criterion=p["criterion"],
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="decision_tree_classifier",
        label="Decision Tree",
        task="classification",
        family="Tree",
        builder=_decision_tree_classifier,
        params=[
            ParamSpec("criterion", "Split criterion", "choice", "gini", choices=["gini", "entropy", "log_loss"]),
            ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 50),
            ParamSpec("min_samples_split", "Min samples to split", "int", 2, 2, 50),
            ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50),
        ],
        supports_proba=True,
        supports_importance=True,
        speed="fast",
        description="A single tree you can read end to end.",
    )
)


def _random_forest_classifier(p, c):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=p["n_estimators"],
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_split=p["min_samples_split"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
        n_jobs=_jobs(c),
    )


register(
    ModelSpec(
        key="random_forest_classifier",
        label="Random Forest",
        task="classification",
        family="Ensemble",
        builder=_random_forest_classifier,
        params=list(_FOREST_PARAMS),
        supports_proba=True,
        supports_importance=True,
        speed="medium",
        tunable=["n_estimators", "max_depth", "min_samples_leaf"],
        description="Bagged trees. Reliable on almost any tabular problem.",
    )
)


def _extra_trees_classifier(p, c):
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(
        n_estimators=p["n_estimators"],
        max_depth=None if p["max_depth"] == 0 else p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
        n_jobs=_jobs(c),
    )


register(
    ModelSpec(
        key="extra_trees_classifier",
        label="Extra Trees",
        task="classification",
        family="Ensemble",
        builder=_extra_trees_classifier,
        params=[
            ParamSpec("n_estimators", "Trees", "int", 200, 10, 1000, step=10),
            ParamSpec("max_depth", "Max depth (0 = unlimited)", "int", 0, 0, 50),
            ParamSpec("min_samples_leaf", "Min samples per leaf", "int", 1, 1, 50),
        ],
        supports_proba=True,
        supports_importance=True,
        speed="medium",
        description="Randomised splits; faster than a forest with similar accuracy.",
    )
)


def _gradient_boosting_classifier(p, c):
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        subsample=p["subsample"],
        min_samples_leaf=p["min_samples_leaf"],
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="gradient_boosting_classifier",
        label="Gradient Boosting",
        task="classification",
        family="Ensemble",
        builder=_gradient_boosting_classifier,
        params=list(_BOOST_PARAMS),
        supports_proba=True,
        supports_importance=True,
        speed="medium",
        tunable=["n_estimators", "learning_rate", "max_depth"],
        description="Sequential boosted trees from scikit-learn.",
    )
)


def _xgb_classifier(p, c):
    xgboost = optional.require("xgboost")
    from models.wrappers import LabelEncodedClassifier

    # XGBoost only accepts integer-coded targets, so wrap it for string labels.
    return LabelEncodedClassifier(xgboost.XGBClassifier(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"],
        reg_lambda=p["reg_lambda"],
        min_child_weight=p["min_child_weight"],
        random_state=_seed(c),
        n_jobs=_jobs(c),
        tree_method="hist",
        device="cuda" if c.get("use_gpu") else "cpu",
        eval_metric="logloss",
        verbosity=0,
    ))


register(
    ModelSpec(
        key="xgboost_classifier",
        label="XGBoost",
        task="classification",
        family="Boosting",
        builder=_xgb_classifier,
        params=list(_XGB_PARAMS),
        requires="xgboost",
        supports_proba=True,
        supports_importance=True,
        supports_early_stopping=True,
        speed="medium",
        tunable=["n_estimators", "learning_rate", "max_depth", "subsample"],
        description="Regularised gradient boosting. The usual competition winner.",
    )
)


def _lgbm_classifier(p, c):
    lightgbm = optional.require("lightgbm")

    return lightgbm.LGBMClassifier(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"],
        max_depth=-1 if p["max_depth"] == 0 else p["max_depth"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        reg_alpha=p["reg_alpha"],
        reg_lambda=p["reg_lambda"],
        min_child_samples=p["min_child_samples"],
        class_weight=_class_weight(c),
        random_state=_seed(c),
        n_jobs=_jobs(c),
        verbose=-1,
    )


register(
    ModelSpec(
        key="lightgbm_classifier",
        label="LightGBM",
        task="classification",
        family="Boosting",
        builder=_lgbm_classifier,
        params=list(_LGBM_PARAMS),
        requires="lightgbm",
        supports_proba=True,
        supports_importance=True,
        supports_early_stopping=True,
        speed="fast",
        tunable=["n_estimators", "learning_rate", "num_leaves"],
        description="Histogram-based boosting; very fast on large datasets.",
    )
)


def _catboost_classifier(p, c):
    catboost = optional.require("catboost")

    return catboost.CatBoostClassifier(
        iterations=p["iterations"],
        learning_rate=p["learning_rate"],
        depth=p["depth"],
        l2_leaf_reg=p["l2_leaf_reg"],
        auto_class_weights="Balanced" if c.get("class_weight") else None,
        random_seed=_seed(c),
        verbose=False,
        allow_writing_files=False,
        task_type="GPU" if c.get("use_gpu") else "CPU",
    )


register(
    ModelSpec(
        key="catboost_classifier",
        label="CatBoost",
        task="classification",
        family="Boosting",
        builder=_catboost_classifier,
        params=list(_CATBOOST_PARAMS),
        requires="catboost",
        supports_proba=True,
        supports_importance=True,
        supports_early_stopping=True,
        handles_categorical=True,
        speed="medium",
        tunable=["iterations", "learning_rate", "depth"],
        description="Handles categorical features natively and resists overfitting.",
    )
)


def _gaussian_nb(p, c):
    from sklearn.naive_bayes import GaussianNB

    return GaussianNB(var_smoothing=p["var_smoothing"])


register(
    ModelSpec(
        key="gaussian_nb",
        label="Naive Bayes (Gaussian)",
        task="classification",
        family="Probabilistic",
        builder=_gaussian_nb,
        params=[
            ParamSpec("var_smoothing", "Variance smoothing", "float", 1e-9, 1e-12, 1e-3, log_scale=True)
        ],
        supports_proba=True,
        speed="fast",
        description="Assumes independent Gaussian features. Instant to train.",
    )
)


def _multinomial_nb(p, c):
    from sklearn.naive_bayes import MultinomialNB

    return MultinomialNB(alpha=p["alpha"])


register(
    ModelSpec(
        key="multinomial_nb",
        label="Naive Bayes (Multinomial)",
        task="classification",
        family="Probabilistic",
        builder=_multinomial_nb,
        params=[ParamSpec("alpha", "Additive smoothing", "float", 1.0, 0.001, 10.0, log_scale=True)],
        supports_proba=True,
        speed="fast",
        description="The classic choice for bag-of-words text. Needs non-negative features.",
    )
)


def _knn_classifier(p, c):
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(
        n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"], n_jobs=_jobs(c)
    )


register(
    ModelSpec(
        key="knn_classifier",
        label="K-Nearest Neighbours",
        task="classification",
        family="Instance-based",
        builder=_knn_classifier,
        params=list(_KNN_PARAMS),
        supports_proba=True,
        speed="fast",
        tunable=["n_neighbors", "weights"],
        description="Votes among the k closest points. Scale your features first.",
    )
)


def _mlp_classifier(p, c):
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=_parse_layers(p["hidden_layers"]),
        activation=p["activation"],
        alpha=p["alpha"],
        learning_rate_init=p["learning_rate_init"],
        max_iter=p["max_iter"],
        early_stopping=p["early_stopping"],
        n_iter_no_change=10,
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="mlp_classifier",
        label="Neural Network (MLP)",
        task="classification",
        family="Neural",
        builder=_mlp_classifier,
        params=list(_MLP_PARAMS),
        supports_proba=True,
        supports_early_stopping=True,
        speed="medium",
        tunable=["hidden_layers", "alpha", "learning_rate_init"],
        description="Fully connected network via scikit-learn.",
    )
)


def _lda(p, c):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    solver = p["solver"]
    return LinearDiscriminantAnalysis(
        solver=solver, shrinkage=p["shrinkage"] if solver in {"lsqr", "eigen"} else None
    )


register(
    ModelSpec(
        key="lda",
        label="Linear Discriminant Analysis",
        task="classification",
        family="Probabilistic",
        builder=_lda,
        params=[
            ParamSpec("solver", "Solver", "choice", "svd", choices=["svd", "lsqr", "eigen"]),
            ParamSpec("shrinkage", "Shrinkage", "choice", "auto", choices=["auto", None], advanced=True),
        ],
        supports_proba=True,
        speed="fast",
        description="Projects onto the directions that best separate the classes.",
    )
)


# =============================================================== CLUSTERING ===
def _kmeans(p, c):
    from sklearn.cluster import KMeans

    return KMeans(
        n_clusters=p["n_clusters"], init=p["init"], n_init=p["n_init"],
        max_iter=p["max_iter"], random_state=_seed(c),
    )


register(
    ModelSpec(
        key="kmeans",
        label="K-Means",
        task="clustering",
        family="Centroid",
        builder=_kmeans,
        params=[
            ParamSpec("n_clusters", "Clusters (k)", "int", 3, 2, 50),
            ParamSpec("init", "Initialisation", "choice", "k-means++", choices=["k-means++", "random"]),
            ParamSpec("n_init", "Restarts", "int", 10, 1, 50, advanced=True),
            ParamSpec("max_iter", "Max iterations", "int", 300, 10, 1000, step=10, advanced=True),
        ],
        speed="fast",
        tunable=["n_clusters"],
        description="Partitions into k spherical clusters. Use the elbow plot to pick k.",
    )
)


def _dbscan(p, c):
    from sklearn.cluster import DBSCAN

    return DBSCAN(eps=p["eps"], min_samples=p["min_samples"], metric=p["metric"], n_jobs=_jobs(c))


register(
    ModelSpec(
        key="dbscan",
        label="DBSCAN",
        task="clustering",
        family="Density",
        builder=_dbscan,
        params=[
            ParamSpec("eps", "Epsilon (neighbourhood radius)", "float", 0.5, 0.01, 10.0, step=0.01),
            ParamSpec("min_samples", "Min samples", "int", 5, 2, 100),
            ParamSpec("metric", "Metric", "choice", "euclidean",
                      choices=["euclidean", "manhattan", "cosine"], advanced=True),
        ],
        speed="medium",
        tunable=["eps", "min_samples"],
        description="Finds arbitrary shapes and labels outliers as -1. No k required.",
    )
)


def _agglomerative(p, c):
    from sklearn.cluster import AgglomerativeClustering

    linkage = p["linkage"]
    metric = "euclidean" if linkage == "ward" else p["metric"]
    return AgglomerativeClustering(n_clusters=p["n_clusters"], linkage=linkage, metric=metric)


register(
    ModelSpec(
        key="agglomerative",
        label="Hierarchical (Agglomerative)",
        task="clustering",
        family="Hierarchical",
        builder=_agglomerative,
        params=[
            ParamSpec("n_clusters", "Clusters", "int", 3, 2, 50),
            ParamSpec("linkage", "Linkage", "choice", "ward", choices=["ward", "complete", "average", "single"]),
            ParamSpec("metric", "Metric", "choice", "euclidean",
                      choices=["euclidean", "manhattan", "cosine"], advanced=True),
        ],
        speed="slow",
        tunable=["n_clusters", "linkage"],
        description="Merges clusters bottom-up; produces a dendrogram.",
    )
)


def _gaussian_mixture(p, c):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(
        n_components=p["n_components"],
        covariance_type=p["covariance_type"],
        max_iter=p["max_iter"],
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="gaussian_mixture",
        label="Gaussian Mixture Model",
        task="clustering",
        family="Probabilistic",
        builder=_gaussian_mixture,
        params=[
            ParamSpec("n_components", "Components", "int", 3, 1, 50),
            ParamSpec("covariance_type", "Covariance", "choice", "full",
                      choices=["full", "tied", "diag", "spherical"]),
            ParamSpec("max_iter", "Max iterations", "int", 100, 10, 1000, step=10, advanced=True),
        ],
        supports_proba=True,
        speed="medium",
        tunable=["n_components", "covariance_type"],
        description="Soft clustering with elliptical components and per-point probabilities.",
    )
)


def _mean_shift(p, c):
    from sklearn.cluster import MeanShift

    return MeanShift(bandwidth=None if p["bandwidth"] <= 0 else p["bandwidth"], n_jobs=_jobs(c))


register(
    ModelSpec(
        key="mean_shift",
        label="Mean Shift",
        task="clustering",
        family="Density",
        builder=_mean_shift,
        params=[ParamSpec("bandwidth", "Bandwidth (0 = estimate)", "float", 0.0, 0.0, 10.0, step=0.1)],
        speed="slow",
        description="Discovers the number of clusters by hill-climbing the density.",
    )
)


# ==================================================== DIMENSIONALITY REDUCTION
def _pca(p, c):
    from sklearn.decomposition import PCA

    return PCA(n_components=p["n_components"], whiten=p["whiten"], random_state=_seed(c))


register(
    ModelSpec(
        key="pca",
        label="PCA",
        task="dimensionality",
        family="Linear",
        builder=_pca,
        params=[
            ParamSpec("n_components", "Components", "int", 2, 1, 100),
            ParamSpec("whiten", "Whiten", "bool", False),
        ],
        speed="fast",
        description="Orthogonal projection that keeps the most variance.",
    )
)


def _tsne(p, c):
    from sklearn.manifold import TSNE

    return TSNE(
        n_components=p["n_components"],
        perplexity=p["perplexity"],
        learning_rate=p["learning_rate"],
        max_iter=p["n_iter"],
        init="pca",
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="tsne",
        label="t-SNE",
        task="dimensionality",
        family="Manifold",
        builder=_tsne,
        params=[
            ParamSpec("n_components", "Components", "int", 2, 2, 3),
            ParamSpec("perplexity", "Perplexity", "float", 30.0, 5.0, 100.0, step=1.0),
            ParamSpec("learning_rate", "Learning rate", "float", 200.0, 10.0, 1000.0, step=10.0),
            ParamSpec("n_iter", "Iterations", "int", 1000, 250, 5000, step=50, advanced=True),
        ],
        speed="slow",
        description="Non-linear embedding for visualisation. Transform-only, no predict.",
    )
)


def _umap(p, c):
    umap_module = optional.require("umap")

    return umap_module.UMAP(
        n_components=p["n_components"],
        n_neighbors=p["n_neighbors"],
        min_dist=p["min_dist"],
        random_state=_seed(c),
    )


register(
    ModelSpec(
        key="umap",
        label="UMAP",
        task="dimensionality",
        family="Manifold",
        builder=_umap,
        params=[
            ParamSpec("n_components", "Components", "int", 2, 1, 10),
            ParamSpec("n_neighbors", "Neighbours", "int", 15, 2, 200),
            ParamSpec("min_dist", "Min distance", "float", 0.1, 0.0, 0.99, step=0.01),
        ],
        requires="umap",
        speed="medium",
        description="Preserves local and global structure better than t-SNE, and is faster.",
    )
)


def _truncated_svd(p, c):
    from sklearn.decomposition import TruncatedSVD

    return TruncatedSVD(n_components=p["n_components"], random_state=_seed(c))


register(
    ModelSpec(
        key="truncated_svd",
        label="Truncated SVD (LSA)",
        task="dimensionality",
        family="Linear",
        builder=_truncated_svd,
        params=[ParamSpec("n_components", "Components", "int", 2, 1, 500)],
        speed="fast",
        description="Works directly on sparse matrices; the usual choice after TF-IDF.",
    )
)


def _parse_layers(value: Any) -> tuple[int, ...]:
    """Turn '256,128,64' (or a list/int) into a tuple of layer sizes."""
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value if int(v) > 0) or (100,)
    if isinstance(value, int):
        return (value,)
    try:
        sizes = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
        return sizes or (100,)
    except ValueError:
        return (100,)


def recommended_models(task: str, n_rows: int, n_features: int, *, limit: int = 5) -> list[str]:
    """Heuristic short-list used by AutoML and the 'suggested models' hint."""
    available = [m for m in models_for_task(task) if m.available]
    if not available:
        return []

    def score(spec: ModelSpec) -> float:
        value = 0.0
        if spec.family == "Boosting":
            value += 3.0
        elif spec.family == "Ensemble":
            value += 2.5
        elif spec.family == "Linear":
            value += 1.5
        elif spec.family == "Neural":
            value += 1.0

        # Small data favours simple, low-variance models.
        if n_rows < 500:
            value += 1.5 if spec.family in {"Linear", "Instance-based", "Probabilistic"} else 0.0
            value -= 1.0 if spec.family == "Neural" else 0.0
        if n_rows > 50_000:
            value += 1.5 if spec.speed == "fast" else 0.0
            value -= 2.0 if spec.speed == "slow" else 0.0
        if n_features > 200:
            value += 1.0 if spec.family in {"Boosting", "Linear"} else 0.0
            value -= 1.5 if spec.family == "Instance-based" else 0.0
        return value

    return [spec.key for spec in sorted(available, key=score, reverse=True)[:limit]]
