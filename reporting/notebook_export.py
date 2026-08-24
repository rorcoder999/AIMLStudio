"""Export an experiment as a shareable Jupyter notebook or standalone HTML.

The notebook is generated as plain JSON (no nbformat dependency) and contains
runnable code that reproduces the pipeline end to end.
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from utils.config import APP_NAME, APP_VERSION, environment_snapshot
from utils.state import AppState, TrainedRun


def export_notebook(state: AppState, path: str | Path, *, run: TrainedRun | None = None) -> Path:
    """Write a ``.ipynb`` that reproduces the experiment."""
    target = run or state.best_run()
    path = Path(path)
    if path.suffix != ".ipynb":
        path = path.with_suffix(".ipynb")
    path.parent.mkdir(parents=True, exist_ok=True)

    cells: list[dict[str, Any]] = []

    cells.append(_markdown([
        f"# {state.dataset.name if state.dataset else 'Experiment'} - {APP_NAME} export\n",
        f"\nGenerated {datetime.now().strftime('%Y-%m-%d %H:%M')} by {APP_NAME} v{APP_VERSION}.\n",
        f"\n**Task:** {state.task}  \n",
        f"**Scenario:** {state.scenario or 'custom'}  \n",
        f"**Models trained:** {len(state.runs)}  \n",
        f"**Random seed:** {state.settings.random_seed}\n",
        "\nThis notebook reproduces the pipeline built in the studio. "
        "Point `DATA_PATH` at your data and run all cells.\n",
    ]))

    cells.append(_code([
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.compose import ColumnTransformer\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.impute import SimpleImputer\n",
        "from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder\n",
        "from sklearn.model_selection import train_test_split, cross_validate\n",
        "from sklearn import metrics\n",
        "\n",
        f"RANDOM_STATE = {state.settings.random_seed}\n",
        "np.random.seed(RANDOM_STATE)\n",
    ]))

    source = state.dataset.source_path if state.dataset else None
    cells.append(_markdown(["## 1. Load the data\n"]))
    cells.append(_code([
        f"DATA_PATH = r\"{source}\"\n" if source else "DATA_PATH = 'your_data.csv'\n",
        "df = pd.read_csv(DATA_PATH)\n",
        "print(df.shape)\n",
        "df.head()\n",
    ]))

    if state.dataset:
        target_column = state.dataset.target
        types = state.dataset.feature_types
        drop = list(state.preprocessing.get("drop_columns", []))
        numeric = [c for c in state.dataset.feature_columns()
                   if types.get(c) == "numeric" and c not in drop]
        categorical = [c for c in state.dataset.feature_columns()
                       if types.get(c) in {"categorical", "text"} and c not in drop]

        cells.append(_markdown(["## 2. Preprocessing\n",
                                "\nThe same column groups and transformers the studio used.\n"]))
        cells.append(_code([
            f"TARGET = {target_column!r}\n",
            f"DROP = {drop!r}\n",
            f"NUMERIC = {numeric!r}\n",
            f"CATEGORICAL = {categorical!r}\n",
            "\n",
            "X = df.drop(columns=[TARGET] + [c for c in DROP if c in df.columns])\n",
            "y = df[TARGET]\n",
            "\n",
            f"numeric_pipe = Pipeline([\n",
            f"    ('impute', SimpleImputer(strategy={_impute_strategy(state)!r})),\n",
            f"    ('scale', {_scaler_code(state)}),\n",
            "])\n",
            "categorical_pipe = Pipeline([\n",
            "    ('impute', SimpleImputer(strategy='most_frequent')),\n",
            "    ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),\n",
            "])\n",
            "preprocess = ColumnTransformer([\n",
            "    ('numeric', numeric_pipe, NUMERIC),\n",
            "    ('categorical', categorical_pipe, CATEGORICAL),\n",
            "], remainder='drop')\n",
        ]))

        cells.append(_markdown(["## 3. Train/test split\n"]))
        cells.append(_code([
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            f"    X, y, test_size={state.split.test_size}, random_state=RANDOM_STATE,\n",
            f"    stratify=y if {state.split.stratify and state.task == 'classification'} else None,\n",
            ")\n",
            "print(X_train.shape, X_test.shape)\n",
        ]))

    if target is not None:
        cells.append(_markdown([f"## 4. Model - {target.model_label}\n",
                                f"\nBest run: `{target.name}`\n"]))
        cells.append(_code([
            f"{_estimator_import(target)}\n",
            "\n",
            f"model = {_estimator_code(target)}\n",
            "pipe = Pipeline([('preprocess', preprocess), ('model', model)])\n",
            "pipe.fit(X_train, y_train)\n",
            "y_pred = pipe.predict(X_test)\n",
        ]))

        cells.append(_markdown(["## 5. Evaluation\n",
                                "\nScores recorded in the studio:\n\n"]
                               + [f"- **{k}**: {v:.4f}\n" for k, v in sorted(target.metrics.items())
                                  if isinstance(v, (int, float)) and np.isfinite(v)]))
        cells.append(_code(_evaluation_code(target.task)))

        cells.append(_markdown(["## 6. Save the model\n"]))
        cells.append(_code([
            "import joblib\n",
            f"joblib.dump(pipe, '{target.model_key}_model.pkl')\n",
            "print('saved')\n",
        ]))

    if len(state.runs) > 1:
        cells.append(_markdown(["## 7. All runs from this experiment\n"]))
        rows = "\n".join(
            f"| {r.name} | {r.model_label} | "
            + " | ".join(f"{v:.4f}" for k, v in sorted(r.metrics.items())[:3]
                         if isinstance(v, (int, float)))
            + f" | {r.fit_seconds:.2f}s |"
            for r in state.runs
        )
        keys = sorted(state.runs[0].metrics)[:3]
        cells.append(_markdown([
            "| Run | Model | " + " | ".join(keys) + " | Fit time |\n",
            "|---|---|" + "---|" * (len(keys) + 1) + "\n",
            rows + "\n",
        ]))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": environment_snapshot()["python"]},
            "generated_by": f"{APP_NAME} v{APP_VERSION}",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return path


def _markdown(source: list[str]) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def _code(source: list[str]) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source}


def _impute_strategy(state: AppState) -> str:
    mode = state.preprocessing.get("numeric_impute", "median")
    return mode if mode in {"mean", "median", "most_frequent", "constant"} else "median"


def _scaler_code(state: AppState) -> str:
    return {
        "standard": "StandardScaler()",
        "minmax": "MinMaxScaler()",
        "robust": "RobustScaler()",
        "none": "'passthrough'",
    }.get(state.preprocessing.get("scaler", "standard"), "StandardScaler()")


_IMPORTS = {
    "logistic_regression": "from sklearn.linear_model import LogisticRegression",
    "linear_regression": "from sklearn.linear_model import LinearRegression",
    "ridge": "from sklearn.linear_model import Ridge",
    "lasso": "from sklearn.linear_model import Lasso",
    "elasticnet": "from sklearn.linear_model import ElasticNet",
    "random_forest_classifier": "from sklearn.ensemble import RandomForestClassifier",
    "random_forest_regressor": "from sklearn.ensemble import RandomForestRegressor",
    "extra_trees_classifier": "from sklearn.ensemble import ExtraTreesClassifier",
    "extra_trees_regressor": "from sklearn.ensemble import ExtraTreesRegressor",
    "gradient_boosting_classifier": "from sklearn.ensemble import GradientBoostingClassifier",
    "gradient_boosting_regressor": "from sklearn.ensemble import GradientBoostingRegressor",
    "decision_tree_classifier": "from sklearn.tree import DecisionTreeClassifier",
    "decision_tree_regressor": "from sklearn.tree import DecisionTreeRegressor",
    "svc": "from sklearn.svm import SVC",
    "svr": "from sklearn.svm import SVR",
    "knn_classifier": "from sklearn.neighbors import KNeighborsClassifier",
    "knn_regressor": "from sklearn.neighbors import KNeighborsRegressor",
    "gaussian_nb": "from sklearn.naive_bayes import GaussianNB",
    "multinomial_nb": "from sklearn.naive_bayes import MultinomialNB",
    "mlp_classifier": "from sklearn.neural_network import MLPClassifier",
    "mlp_regressor": "from sklearn.neural_network import MLPRegressor",
    "lda": "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
    "xgboost_classifier": "from xgboost import XGBClassifier",
    "xgboost_regressor": "from xgboost import XGBRegressor",
    "lightgbm_classifier": "from lightgbm import LGBMClassifier",
    "lightgbm_regressor": "from lightgbm import LGBMRegressor",
    "catboost_classifier": "from catboost import CatBoostClassifier",
    "catboost_regressor": "from catboost import CatBoostRegressor",
    "kmeans": "from sklearn.cluster import KMeans",
    "dbscan": "from sklearn.cluster import DBSCAN",
    "agglomerative": "from sklearn.cluster import AgglomerativeClustering",
    "gaussian_mixture": "from sklearn.mixture import GaussianMixture",
}

_CLASSES = {key: line.rsplit(" import ", 1)[1] for key, line in _IMPORTS.items()}


def _estimator_import(run: TrainedRun) -> str:
    return _IMPORTS.get(run.model_key, "# This model is specific to the studio; see models/registry.py")


def _estimator_code(run: TrainedRun) -> str:
    class_name = _CLASSES.get(run.model_key)
    if class_name is None:
        return f"None  # {run.model_label}: rebuild via models.registry.get({run.model_key!r}).build()"

    skip = {"hidden_layers", "probability"}
    arguments = [
        f"{name}={value!r}" for name, value in sorted(run.params.items())
        if name not in skip and value is not None
    ]
    if "random_state" not in run.params and "random" not in class_name.lower():
        arguments.append("random_state=RANDOM_STATE")
    return f"{class_name}(\n    " + ",\n    ".join(arguments) + ",\n)"


def _evaluation_code(task: str) -> list[str]:
    if task == "classification":
        return [
            "print(metrics.classification_report(y_test, y_pred))\n",
            "print('Accuracy:', metrics.accuracy_score(y_test, y_pred))\n",
            "print('F1 (weighted):', metrics.f1_score(y_test, y_pred, average='weighted'))\n",
            "\n",
            "cm = metrics.confusion_matrix(y_test, y_pred)\n",
            "print(cm)\n",
        ]
    if task == "regression":
        return [
            "mse = metrics.mean_squared_error(y_test, y_pred)\n",
            "print('R2  :', metrics.r2_score(y_test, y_pred))\n",
            "print('RMSE:', np.sqrt(mse))\n",
            "print('MAE :', metrics.mean_absolute_error(y_test, y_pred))\n",
        ]
    return [
        "labels = pipe.named_steps['model'].labels_\n",
        "print('Silhouette:', metrics.silhouette_score(preprocess.fit_transform(X), labels))\n",
    ]


# ------------------------------------------------------------------- HTML
def export_html(state: AppState, path: str | Path, *, run: TrainedRun | None = None) -> Path:
    """A single self-contained HTML summary with embedded charts."""
    import base64
    import io

    from evaluation.metrics import format_metric, metric_catalogue
    from reporting.pdf_report import _plot, _report_figures

    target = run or state.best_run()
    path = Path(path)
    if path.suffix != ".html":
        path = path.with_suffix(".html")
    path.parent.mkdir(parents=True, exist_ok=True)

    def escape(value: Any) -> str:
        return html.escape(str(value))

    parts: list[str] = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{escape(APP_NAME)} report</title>",
        "<style>",
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:2rem;",
        "background:#f6f8fa;color:#1a1a1a;line-height:1.55}",
        ".wrap{max-width:1000px;margin:0 auto}",
        "h1{color:#1f4e79;margin-bottom:.2rem}h2{color:#2e75b6;margin-top:2rem;",
        "border-bottom:2px solid #e1e8ef;padding-bottom:.3rem}",
        ".meta{color:#6b7280;font-size:.9rem;margin-bottom:1.5rem}",
        ".cards{display:flex;flex-wrap:wrap;gap:1rem;margin:1rem 0}",
        ".card{background:#fff;border:1px solid #e1e8ef;border-radius:10px;padding:1rem 1.3rem;min-width:150px}",
        ".card .v{font-size:1.6rem;font-weight:700;color:#1f4e79}",
        ".card .l{font-size:.78rem;color:#6b7280;text-transform:uppercase;letter-spacing:.04em}",
        "table{border-collapse:collapse;width:100%;background:#fff;margin:.8rem 0;",
        "border-radius:8px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.06)}",
        "th{background:#1f4e79;color:#fff;text-align:left;padding:.55rem .8rem;font-size:.85rem}",
        "td{padding:.5rem .8rem;border-top:1px solid #eef2f6;font-size:.88rem}",
        "tr:nth-child(even) td{background:#fafcfe}",
        "img{max-width:100%;border:1px solid #e1e8ef;border-radius:8px;background:#fff;margin:.6rem 0}",
        "@media(prefers-color-scheme:dark){body{background:#161b22;color:#e6edf3}",
        ".card,table{background:#21262d;border-color:#30363d}td{border-color:#30363d}",
        "tr:nth-child(even) td{background:#1c2128}h1{color:#79b8ff}h2{color:#79b8ff;border-color:#30363d}}",
        "</style></head><body><div class='wrap'>",
        f"<h1>{escape(state.dataset.name if state.dataset else 'Experiment')}</h1>",
        f"<div class='meta'>{escape(APP_NAME)} v{APP_VERSION} &middot; "
        f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')} &middot; "
        f"task: {escape(state.task)} &middot; seed: {state.settings.random_seed}</div>",
    ]

    if target is not None:
        metric_name, metric_value = target.primary_metric()
        parts.append("<div class='cards'>")
        for label, value in [
            ("Best model", target.model_label),
            (metric_name, format_metric(metric_name, metric_value)),
            ("Models trained", str(len(state.runs))),
            ("Fit time", f"{target.fit_seconds:.2f}s"),
        ]:
            parts.append(f"<div class='card'><div class='v'>{escape(value)}</div>"
                         f"<div class='l'>{escape(label)}</div></div>")
        parts.append("</div>")

        parts.append("<h2>Metrics</h2><table><tr><th>Metric</th><th>Value</th></tr>")
        for key, label, higher, _ in metric_catalogue(target.task):
            if key in target.metrics:
                arrow = "&uarr;" if higher else "&darr;"
                parts.append(f"<tr><td>{escape(label)} {arrow}</td>"
                             f"<td>{escape(format_metric(key, target.metrics[key]))}</td></tr>")
        parts.append("</table>")

        parts.append("<h2>Hyperparameters</h2><table><tr><th>Name</th><th>Value</th></tr>")
        for name, value in sorted(target.params.items()):
            parts.append(f"<tr><td>{escape(name)}</td><td>{escape(value)}</td></tr>")
        parts.append("</table>")

        parts.append("<h2>Charts</h2>")
        for caption, figure in _report_figures(target):
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=110, facecolor="white", bbox_inches="tight")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            parts.append(f"<p><strong>{escape(caption)}</strong></p>"
                         f"<img alt='{escape(caption)}' src='data:image/png;base64,{encoded}'>")

    if state.runs:
        parts.append("<h2>All runs</h2><table><tr><th>#</th><th>Run</th><th>Model</th>"
                     "<th>Metric</th><th>Fit time</th></tr>")
        ordered = sorted(
            state.runs,
            key=lambda r: r.primary_metric()[1] if np.isfinite(r.primary_metric()[1]) else -np.inf,
            reverse=True,
        )
        for position, item in enumerate(ordered, start=1):
            key, value = item.primary_metric()
            parts.append(
                f"<tr><td>{position}</td><td>{escape(item.name)}</td><td>{escape(item.model_label)}</td>"
                f"<td>{escape(key)} = {escape(format_metric(key, value))}</td>"
                f"<td>{item.fit_seconds:.2f}s</td></tr>"
            )
        parts.append("</table>")

    environment = environment_snapshot()
    parts.append("<h2>Environment</h2><table><tr><th>Component</th><th>Version</th></tr>")
    parts.append(f"<tr><td>Python</td><td>{escape(environment['python'])}</td></tr>")
    parts.append(f"<tr><td>Platform</td><td>{escape(environment['platform'])}</td></tr>")
    for library, version in sorted(environment["libraries"].items()):
        parts.append(f"<tr><td>{escape(library)}</td><td>{escape(version)}</td></tr>")
    parts.append("</table></div></body></html>")

    path.write_text("".join(parts), encoding="utf-8")
    return path
