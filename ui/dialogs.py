"""Settings, help and about dialogs."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from utils import optional
from utils.config import APP_NAME, APP_VERSION, Settings, environment_snapshot

SHORTCUTS = [
    ("Ctrl+O", "Open a project (.aiml)"),
    ("Ctrl+S", "Save the current project"),
    ("Ctrl+Shift+S", "Save the project under a new name"),
    ("Ctrl+N", "New project"),
    ("Ctrl+D", "Load a data file"),
    ("Ctrl+L", "Open the scenario picker"),
    ("Ctrl+T", "Go to Train"),
    ("Ctrl+E", "Go to Evaluate"),
    ("Ctrl+R", "Start training the selected model"),
    ("Ctrl+.", "Interrupt the running training job"),
    ("Ctrl+P", "Export a PDF report"),
    ("Ctrl+K", "Toggle dark / light theme"),
    ("F1", "This help window"),
    ("F5", "Refresh the current page"),
    ("Alt+1 .. Alt+9", "Jump to the nth sidebar page"),
    ("Escape", "Close a dialog"),
]


class SettingsDialog(ctk.CTkToplevel):
    """Edit and persist user preferences."""

    def __init__(self, master: Any, settings: Settings, on_apply: Callable[[Settings], None]) -> None:
        super().__init__(master)
        self.title("Settings")
        self.geometry("560x620")
        self.transient(master.winfo_toplevel())
        self.grab_set()

        self.settings = settings
        self.on_apply = on_apply

        tabs = ctk.CTkTabview(self)
        tabs.pack(fill="both", expand=True, padx=12, pady=(12, 6))
        for name in ("General", "Defaults", "Environment"):
            tabs.add(name)

        self._build_general(tabs.tab("General"))
        self._build_defaults(tabs.tab("Defaults"))
        self._build_environment(tabs.tab("Environment"))

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=12, pady=(0, 12))
        ctk.CTkButton(buttons, text="Apply", width=100, command=self._apply).pack(side="right", padx=4)
        ctk.CTkButton(buttons, text="Cancel", width=100, fg_color=("gray70", "gray30"),
                      command=self.destroy).pack(side="right")

    def _build_general(self, parent: Any) -> None:
        frame = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        frame.pack(fill="both", expand=True)

        ctk.CTkLabel(frame, text="Appearance", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(6, 2))
        self._theme = ctk.CTkOptionMenu(frame, values=["dark", "light", "system"])
        self._theme.set(self.settings.theme)
        self._theme.pack(fill="x", pady=2)

        ctk.CTkLabel(frame, text="Accent colour (applies on restart)", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(10, 2))
        self._colour = ctk.CTkOptionMenu(frame, values=["blue", "green", "dark-blue"])
        self._colour.set(self.settings.color_theme)
        self._colour.pack(fill="x", pady=2)

        ctk.CTkLabel(frame, text="Random seed", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(10, 2))
        ctk.CTkLabel(frame, text="Every split, model and resampler uses this seed, so runs reproduce.",
                     anchor="w", justify="left", wraplength=460, font=ctk.CTkFont(size=10),
                     text_color=("gray45", "gray60")).pack(fill="x")
        self._seed = ctk.CTkEntry(frame)
        self._seed.insert(0, str(self.settings.random_seed))
        self._seed.pack(fill="x", pady=2)

        ctk.CTkLabel(frame, text="Preview rows", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(10, 2))
        self._preview_caption = ctk.CTkLabel(frame, text=f"{self.settings.preview_rows} rows", anchor="w")
        self._preview_caption.pack(fill="x")
        self._preview = ctk.CTkSlider(frame, from_=20, to=1000, number_of_steps=49,
                                      command=lambda v: self._preview_caption.configure(
                                          text=f"{int(round(float(v)))} rows"))
        self._preview.set(self.settings.preview_rows)
        self._preview.pack(fill="x", pady=2)

        ctk.CTkLabel(frame, text="Parallel jobs (-1 = all cores)", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(10, 2))
        ctk.CTkLabel(frame, text="Datasets under 5,000 rows always run single-threaded - "
                                "worker start-up costs more than it saves.",
                     anchor="w", justify="left", wraplength=460, font=ctk.CTkFont(size=10),
                     text_color=("gray45", "gray60")).pack(fill="x")
        self._jobs = ctk.CTkEntry(frame)
        self._jobs.insert(0, str(self.settings.n_jobs))
        self._jobs.pack(fill="x", pady=2)

        available, description = optional.gpu_available()
        self._gpu = ctk.CTkSwitch(frame, text="Use the GPU for deep learning when available")
        if self.settings.use_gpu and available:
            self._gpu.select()
        if not available:
            self._gpu.configure(state="disabled")
        self._gpu.pack(fill="x", pady=(12, 2))
        ctk.CTkLabel(frame, text=description, anchor="w", justify="left", wraplength=460,
                     font=ctk.CTkFont(size=10), text_color=("gray45", "gray60")).pack(fill="x")

    def _build_defaults(self, parent: Any) -> None:
        frame = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        frame.pack(fill="both", expand=True)

        from preprocessing.pipeline import CATEGORICAL_IMPUTERS, ENCODERS, NUMERIC_IMPUTERS, SCALER_LABELS

        ctk.CTkLabel(frame, text="These apply to new projects and scenarios.", anchor="w",
                     justify="left", wraplength=460, font=ctk.CTkFont(size=10),
                     text_color=("gray45", "gray60")).pack(fill="x", pady=(6, 8))

        self._test_caption = ctk.CTkLabel(
            frame, text=f"Default test size: {self.settings.default_test_size:.0%}", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"))
        self._test_caption.pack(fill="x", pady=(4, 2))
        self._test_size = ctk.CTkSlider(frame, from_=0.05, to=0.5, number_of_steps=45,
                                        command=lambda v: self._test_caption.configure(
                                            text=f"Default test size: {float(v):.0%}"))
        self._test_size.set(self.settings.default_test_size)
        self._test_size.pack(fill="x", pady=2)

        self._folds_caption = ctk.CTkLabel(
            frame, text=f"Default CV folds: {self.settings.default_cv_folds}", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"))
        self._folds_caption.pack(fill="x", pady=(10, 2))
        self._folds = ctk.CTkSlider(frame, from_=2, to=10, number_of_steps=8,
                                    command=lambda v: self._folds_caption.configure(
                                        text=f"Default CV folds: {int(round(float(v)))}"))
        self._folds.set(self.settings.default_cv_folds)
        self._folds.pack(fill="x", pady=2)

        for label, attribute, options in [
            ("Numeric missing values", "default_numeric_imputer", NUMERIC_IMPUTERS),
            ("Numeric scaling", "default_scaler", SCALER_LABELS),
            ("Categorical missing values", "default_categorical_imputer", CATEGORICAL_IMPUTERS),
            ("Categorical encoding", "default_encoder", ENCODERS),
        ]:
            ctk.CTkLabel(frame, text=label, anchor="w",
                         font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(10, 2))
            menu = ctk.CTkOptionMenu(frame, values=list(options.keys()))
            menu.set(getattr(self.settings, attribute))
            menu.pack(fill="x", pady=2)
            setattr(self, f"_{attribute}", menu)

        self._shap_caption = ctk.CTkLabel(
            frame, text=f"SHAP time budget: {self.settings.shap_time_budget:.0f}s", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"))
        self._shap_caption.pack(fill="x", pady=(10, 2))
        self._shap = ctk.CTkSlider(frame, from_=1, to=60, number_of_steps=59,
                                   command=lambda v: self._shap_caption.configure(
                                       text=f"SHAP time budget: {float(v):.0f}s"))
        self._shap.set(self.settings.shap_time_budget)
        self._shap.pack(fill="x", pady=2)

    def _build_environment(self, parent: Any) -> None:
        frame = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        frame.pack(fill="both", expand=True)

        environment = environment_snapshot()
        ctk.CTkLabel(frame, text=f"{APP_NAME} v{APP_VERSION}", anchor="w",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(fill="x", pady=(6, 2))
        ctk.CTkLabel(frame, text=f"Python {environment['python']} on {environment['platform']}",
                     anchor="w", font=ctk.CTkFont(size=11)).pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(frame, text="Optional libraries", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(fill="x", pady=(6, 4))
        for row in optional.availability_report():
            mark = "installed" if row["available"] else "missing"
            colour = ("#2E7D32", "#66BB6A") if row["available"] else ("#B5651D", "#E0A458")
            text = f"{row['package']:<20} {mark}"
            if row["available"] and row["version"]:
                text += f"  v{row['version']}"
            text += f"\n     {row['purpose']}"
            if not row["available"]:
                text += f"   ->  pip install {row['package']}"
            ctk.CTkLabel(frame, text=text, anchor="w", justify="left", wraplength=470,
                         font=ctk.CTkFont(family="Consolas", size=10),
                         text_color=colour).pack(fill="x", pady=2)

    def _apply(self) -> None:
        settings = self.settings
        settings.theme = self._theme.get()
        settings.color_theme = self._colour.get()
        try:
            settings.random_seed = int(self._seed.get())
        except ValueError:
            pass
        try:
            settings.n_jobs = int(self._jobs.get())
        except ValueError:
            pass
        settings.preview_rows = int(round(self._preview.get()))
        settings.use_gpu = bool(self._gpu.get())
        settings.default_test_size = round(float(self._test_size.get()), 2)
        settings.default_cv_folds = int(round(self._folds.get()))
        settings.default_numeric_imputer = self._default_numeric_imputer.get()
        settings.default_scaler = self._default_scaler.get()
        settings.default_categorical_imputer = self._default_categorical_imputer.get()
        settings.default_encoder = self._default_encoder.get()
        settings.shap_time_budget = float(self._shap.get())
        settings.save()

        self.on_apply(settings)
        self.destroy()


class HelpDialog(ctk.CTkToplevel):
    """Keyboard shortcuts and a short guide to the workflow."""

    def __init__(self, master: Any) -> None:
        super().__init__(master)
        self.title("Help")
        self.geometry("640x600")
        self.transient(master.winfo_toplevel())

        tabs = ctk.CTkTabview(self)
        tabs.pack(fill="both", expand=True, padx=12, pady=12)
        for name in ("Getting started", "Keyboard shortcuts", "About"):
            tabs.add(name)

        guide = ctk.CTkScrollableFrame(tabs.tab("Getting started"), fg_color="transparent")
        guide.pack(fill="both", expand=True)
        steps = [
            ("1. Load data", "Use Data > Load file for CSV, Excel, JSON or Parquet, or point the "
                             "studio at a folder of images. Scenarios give you a ready dataset."),
            ("2. Pick a target", "Choose the column to predict. The task type is inferred, and you "
                                 "can override it."),
            ("3. Build the pipeline", "Preprocessing handles missing values, scaling, encoding, "
                                      "outliers and imbalance. Everything is fitted inside the "
                                      "training fold, so nothing leaks."),
            ("4. Choose a model", "Model Selection groups algorithms by family. Models needing an "
                                  "uninstalled library are shown but disabled."),
            ("5. Tune (optional)", "Grid, random or Bayesian search, cross-validated inside the "
                                   "training split."),
            ("6. Train", "Training runs on a worker thread; you can interrupt it at any point."),
            ("7. Evaluate", "Metrics, confusion matrix, ROC, residuals, SHAP and partial dependence."),
            ("8. Compare", "Rank runs, build voting/stacking/blending ensembles, and run an A/B "
                           "significance test."),
            ("9. Export", "Save a .pkl or .joblib model, a PDF/HTML report, a notebook, or the whole "
                          "project as .aiml."),
        ]
        for title, body in steps:
            ctk.CTkLabel(guide, text=title, anchor="w",
                         font=ctk.CTkFont(size=13, weight="bold")).pack(fill="x", pady=(10, 2))
            ctk.CTkLabel(guide, text=body, anchor="w", justify="left", wraplength=560,
                         font=ctk.CTkFont(size=11)).pack(fill="x")

        shortcuts = ctk.CTkScrollableFrame(tabs.tab("Keyboard shortcuts"), fg_color="transparent")
        shortcuts.pack(fill="both", expand=True)
        for combination, description in SHORTCUTS:
            row = ctk.CTkFrame(shortcuts, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=combination, width=140, anchor="w",
                         font=ctk.CTkFont(family="Consolas", size=11, weight="bold")).pack(side="left")
            ctk.CTkLabel(row, text=description, anchor="w",
                         font=ctk.CTkFont(size=11)).pack(side="left", fill="x", expand=True)

        about = ctk.CTkScrollableFrame(tabs.tab("About"), fg_color="transparent")
        about.pack(fill="both", expand=True)
        environment = environment_snapshot()
        ctk.CTkLabel(about, text=APP_NAME, font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(10, 2))
        ctk.CTkLabel(about, text=f"Version {APP_VERSION}", font=ctk.CTkFont(size=12)).pack()
        ctk.CTkLabel(
            about,
            text="A fully offline workbench for training, evaluating, comparing and deploying "
                 "machine-learning models across tabular, image, text and time-series data.",
            wraplength=520, justify="center", font=ctk.CTkFont(size=11),
        ).pack(pady=12, padx=20)
        ctk.CTkLabel(about, text=f"Python {environment['python']}  |  {environment['platform']}",
                     font=ctk.CTkFont(size=11), text_color=("gray45", "gray60")).pack()

        libraries = "\n".join(f"{k}  {v}" for k, v in sorted(environment["libraries"].items()))
        box = ctk.CTkTextbox(about, height=220, font=ctk.CTkFont(family="Consolas", size=10))
        box.pack(fill="both", expand=True, padx=20, pady=12)
        box.insert("end", libraries)
        box.configure(state="disabled")

        ctk.CTkButton(self, text="Close", width=100, command=self.destroy).pack(pady=(0, 12))
