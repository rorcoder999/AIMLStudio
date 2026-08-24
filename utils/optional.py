"""Optional dependency registry.

The studio degrades gracefully: every heavyweight library is optional and the UI
greys out the features that need a missing one instead of crashing.  Availability
is probed with ``importlib.util.find_spec`` so start-up stays fast -- the actual
import only happens when a feature is used.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Dependency:
    key: str
    module: str
    pip_name: str
    purpose: str
    version: str | None = None
    _checked: bool = field(default=False, repr=False)
    _available: bool = field(default=False, repr=False)

    @property
    def available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                self._available = importlib.util.find_spec(self.module) is not None
            except (ImportError, ValueError):
                self._available = False
        return self._available

    def load(self) -> Any:
        """Import and return the module, raising a helpful error if missing."""
        if not self.available:
            raise MissingDependency(self)
        module = importlib.import_module(self.module)
        self.version = getattr(module, "__version__", None)
        return module


class MissingDependency(ImportError):
    def __init__(self, dep: Dependency) -> None:
        self.dep = dep
        super().__init__(
            f"{dep.purpose} requires the '{dep.pip_name}' package, which is not "
            f"installed.\n\nInstall it with:  pip install {dep.pip_name}"
        )


DEPENDENCIES: dict[str, Dependency] = {
    d.key: d
    for d in [
        Dependency("xgboost", "xgboost", "xgboost", "XGBoost models"),
        Dependency("lightgbm", "lightgbm", "lightgbm", "LightGBM models"),
        Dependency("catboost", "catboost", "catboost", "CatBoost models"),
        Dependency("tensorflow", "tensorflow", "tensorflow", "Keras deep learning"),
        Dependency("shap", "shap", "shap", "SHAP model explanations"),
        Dependency("imblearn", "imblearn", "imbalanced-learn", "SMOTE / ADASYN resampling"),
        Dependency("skopt", "skopt", "scikit-optimize", "Bayesian hyperparameter search"),
        Dependency("cv2", "cv2", "opencv-python", "Image loading and augmentation"),
        Dependency("skimage", "skimage", "scikit-image", "Advanced image preprocessing"),
        Dependency("reportlab", "reportlab", "reportlab", "PDF report export"),
        Dependency("pyarrow", "pyarrow", "pyarrow", "Parquet file support"),
        Dependency("openpyxl", "openpyxl", "openpyxl", "Excel file support"),
        Dependency("seaborn", "seaborn", "seaborn", "Enhanced plot styling"),
        Dependency("umap", "umap", "umap-learn", "UMAP dimensionality reduction"),
        Dependency("onnx", "skl2onnx", "skl2onnx", "ONNX model export"),
        Dependency("rasterio", "rasterio", "rasterio", "GeoTIFF / satellite rasters with CRS"),
        Dependency("tifffile", "tifffile", "tifffile", "Multi-page TIFF reading (raster fallback)"),
    ]
}


def has(key: str) -> bool:
    """True when the optional dependency identified by ``key`` is importable."""
    dep = DEPENDENCIES.get(key)
    return bool(dep and dep.available)


def require(key: str) -> Any:
    """Import an optional dependency or raise :class:`MissingDependency`."""
    dep = DEPENDENCIES.get(key)
    if dep is None:
        raise KeyError(f"Unknown optional dependency '{key}'")
    return dep.load()


def missing_reason(key: str) -> str:
    """Human readable explanation used to disable widgets in the UI."""
    dep = DEPENDENCIES.get(key)
    if dep is None:
        return f"Unknown dependency '{key}'"
    return f"Needs '{dep.pip_name}'  (pip install {dep.pip_name})"


def availability_report() -> list[dict[str, Any]]:
    """Snapshot of every optional dependency, for the Settings / About dialog."""
    rows = []
    for dep in DEPENDENCIES.values():
        version = None
        if dep.available:
            try:
                version = getattr(importlib.import_module(dep.module), "__version__", "?")
            except Exception:  # pragma: no cover - broken install
                version = "import error"
        rows.append(
            {
                "key": dep.key,
                "package": dep.pip_name,
                "purpose": dep.purpose,
                "available": dep.available,
                "version": version,
            }
        )
    return sorted(rows, key=lambda r: (not r["available"], r["package"]))


def gpu_available() -> tuple[bool, str]:
    """Detect a usable GPU for deep learning, returning (available, description)."""
    if has("tensorflow"):
        try:
            tf = require("tensorflow")
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                names = ", ".join(g.name.split("/")[-1] for g in gpus)
                return True, f"TensorFlow sees {len(gpus)} GPU(s): {names}"
            return False, "TensorFlow installed but no CUDA device detected"
        except Exception as exc:  # pragma: no cover - driver dependent
            return False, f"GPU probe failed: {exc}"
    return False, "TensorFlow not installed - deep learning runs on the CPU fallback"
