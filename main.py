"""AI/ML Training Studio - application entry point.

Run with:  python main.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Make the package importable when main.py is launched from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

MINIMUM_PYTHON = (3, 11)

REQUIRED = [
    ("customtkinter", "customtkinter"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("joblib", "joblib"),
    ("sqlalchemy", "sqlalchemy"),
]


def check_environment() -> list[str]:
    """Return a list of problems that would stop the studio from starting."""
    problems: list[str] = []

    if sys.version_info < MINIMUM_PYTHON:
        problems.append(
            f"Python {MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]}+ is required "
            f"(this is {sys.version_info.major}.{sys.version_info.minor})."
        )

    import importlib.util

    missing = [
        package for module, package in REQUIRED
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        problems.append(
            "Missing required packages: " + ", ".join(missing)
            + "\n\nInstall them with:\n    pip install -r requirements.txt"
        )

    try:
        import tkinter  # noqa: F401
    except ImportError:
        problems.append(
            "Tkinter is not available. On Linux install it with:\n"
            "    sudo apt install python3-tk"
        )

    return problems


def main() -> int:
    problems = check_environment()
    if problems:
        print("AI/ML Training Studio cannot start:\n")
        for problem in problems:
            print(f"  * {problem}\n")
        return 1

    try:
        from ui.app import run

        run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception:
        print("The studio crashed. Full traceback:\n")
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
