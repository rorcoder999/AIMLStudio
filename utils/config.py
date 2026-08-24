"""Application paths, persisted settings and reproducibility helpers."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

APP_NAME = "AI/ML Training Studio"
APP_VERSION = "1.0.0"
PROJECT_EXTENSION = ".aiml"

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
PROJECTS_DIR = WORKSPACE_DIR / "projects"
REPORTS_DIR = WORKSPACE_DIR / "reports"
DATASETS_DIR = ROOT_DIR / "scenarios" / "datasets"
SETTINGS_PATH = WORKSPACE_DIR / "settings.json"
DB_PATH = WORKSPACE_DIR / "studio.db"

DEFAULT_SEED = 42


def ensure_directories() -> None:
    for path in (WORKSPACE_DIR, MODELS_DIR, PROJECTS_DIR, REPORTS_DIR, DATASETS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """User preferences persisted to ``workspace/settings.json``."""

    theme: str = "dark"                     # dark | light | system
    color_theme: str = "blue"               # blue | green | dark-blue
    random_seed: int = DEFAULT_SEED
    preview_rows: int = 100
    default_test_size: float = 0.2
    default_cv_folds: int = 5
    default_scaler: str = "standard"
    default_numeric_imputer: str = "median"
    default_categorical_imputer: str = "most_frequent"
    default_encoder: str = "onehot"
    auto_profile_on_load: bool = True
    shap_time_budget: float = 5.0
    n_jobs: int = -1
    use_gpu: bool = False
    recent_projects: list[str] = field(default_factory=list)

    @classmethod
    def load(cls) -> "Settings":
        if SETTINGS_PATH.exists():
            try:
                data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
                return cls(**known)
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        return cls()

    def save(self) -> None:
        ensure_directories()
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def remember_project(self, path: str) -> None:
        entries = [p for p in self.recent_projects if p != path]
        entries.insert(0, path)
        self.recent_projects = entries[:10]
        self.save()


def set_global_seed(seed: int) -> None:
    """Seed every RNG we can reach so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # pragma: no cover - only when TF is installed
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass


def environment_snapshot() -> dict[str, Any]:
    """Library versions recorded with every experiment for reproducibility."""
    from utils import optional

    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "sklearn", "scipy", "matplotlib"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "?")
        except Exception:
            versions[name] = "missing"
    for row in optional.availability_report():
        if row["available"]:
            versions[row["package"]] = row["version"] or "?"

    return {
        "app_version": APP_VERSION,
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "libraries": versions,
    }


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"
