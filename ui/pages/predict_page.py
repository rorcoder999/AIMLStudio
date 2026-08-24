"""Predict page: single-instance form input and batch inference on new files."""

from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk
import numpy as np
import pandas as pd

from ui.pages.base import Page
from ui.widgets import Card, DataTable, LogPane, PlotFrame, info_banner, option_menu
from utils.events import RUNS_CHANGED


class PredictPage(Page):
    title = "Predict"
    subtitle = "Run a trained model on new inputs, one row at a time or a whole file at once."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=0)     # model selector stays compact
        self.content.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(self.content, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(bar, text="Model", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._run_menu = option_menu(bar, ["-"], command=self._on_run_change, width=320)
        self._run_menu.pack(side="left", padx=8)
        self._model_note = ctk.CTkLabel(bar, text="", anchor="w", font=ctk.CTkFont(size=10),
                                        text_color=("gray45", "gray60"))
        self._model_note.pack(side="left", padx=8)

        self._tabs = ctk.CTkTabview(self.content)
        self._tabs.grid(row=1, column=0, sticky="nsew")
        for name in ("Single prediction", "Batch prediction", "Drift check"):
            self._tabs.add(name)
            self._tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._tabs.tab(name).grid_rowconfigure(0, weight=1)

        self._build_single(self._tabs.tab("Single prediction"))
        self._build_batch(self._tabs.tab("Batch prediction"))
        self._build_drift(self._tabs.tab("Drift check"))

        self._current: Any = None
        self._inputs: dict[str, Any] = {}
        self._batch_result: pd.DataFrame | None = None

        self.bus.subscribe(RUNS_CHANGED, lambda **_: self.on_show())

    # ---------------------------------------------------------------- single
    def _build_single(self, parent: Any) -> None:
        parent.grid_columnconfigure(0, weight=3)
        parent.grid_columnconfigure(1, weight=2)
        parent.grid_rowconfigure(0, weight=1)

        form_card = Card(parent, "Input features",
                         "Values start from the median (numeric) or the most common category.")
        form_card.grid(row=0, column=0, sticky="nsew", padx=(6, 4), pady=6)
        form_card.body.grid_rowconfigure(0, weight=1)
        self._form_holder = ctk.CTkScrollableFrame(form_card.body, fg_color="transparent")
        self._form_holder.grid(row=0, column=0, sticky="nsew")
        self._form_holder.grid_columnconfigure(1, weight=1)

        buttons = ctk.CTkFrame(form_card.body, fg_color="transparent")
        buttons.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkButton(buttons, text="Predict", width=120, command=self.predict_single).pack(side="left")
        ctk.CTkButton(buttons, text="Random test row", width=150, fg_color=("gray70", "gray30"),
                      command=self.fill_random).pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Reset", width=90, fg_color=("gray70", "gray30"),
                      command=self.reset_form).pack(side="left")

        right = ctk.CTkFrame(parent, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 6), pady=6)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        result_card = Card(right, "Prediction")
        result_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._prediction_label = ctk.CTkLabel(
            result_card.body, text="-", font=ctk.CTkFont(size=30, weight="bold"),
        )
        self._prediction_label.grid(row=0, column=0, pady=(6, 2))
        self._confidence_label = ctk.CTkLabel(
            result_card.body, text="Fill in the form and press Predict.",
            font=ctk.CTkFont(size=11), text_color=("gray45", "gray60"), wraplength=320,
        )
        self._confidence_label.grid(row=1, column=0, pady=(0, 6))

        self._proba_plot = PlotFrame(right, toolbar=False,
                                     placeholder="Class probabilities appear here.")
        self._proba_plot.grid(row=1, column=0, sticky="nsew")

    def _build_batch(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        controls = Card(parent, "Batch inference",
                        "Upload a file with the same feature columns used for training. "
                        "The target column is optional; when present, accuracy is reported.")
        controls.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        body = controls.body

        buttons = ctk.CTkFrame(body, fg_color="transparent")
        buttons.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(buttons, text="Load file and predict", width=180,
                      command=self.predict_batch).pack(side="left")
        ctk.CTkButton(buttons, text="Predict on the test set", width=180,
                      fg_color=("gray70", "gray30"), command=self.predict_test_set).pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Export results CSV", width=160,
                      command=self.export_batch).pack(side="left")

        self._batch_note = ctk.CTkLabel(body, text="", anchor="w", justify="left", wraplength=760,
                                        font=ctk.CTkFont(size=11))
        self._batch_note.grid(row=1, column=0, sticky="w", pady=(8, 0))

        self._batch_table = DataTable(parent, height=16)
        self._batch_table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _build_drift(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        controls = Card(parent, "Data drift",
                        "Compares a new file's feature distributions against the training data using "
                        "the Population Stability Index. PSI above 0.2 is a meaningful shift.")
        controls.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        ctk.CTkButton(controls.body, text="Load file and compare", width=200,
                      command=self.check_drift).grid(row=0, column=0, sticky="w")
        self._drift_note = ctk.CTkLabel(controls.body, text="", anchor="w", justify="left",
                                        wraplength=760, font=ctk.CTkFont(size=11))
        self._drift_note.grid(row=1, column=0, sticky="w", pady=(8, 0))

        self._drift_table = DataTable(parent, height=16)
        self._drift_table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        usable = [r for r in self.state.runs if r.estimator is not None]
        if not usable:
            self._run_menu.configure(values=["-"])
            self._run_menu.set("-")
            self._model_note.configure(text="No trained model available.")
            return

        names = [r.name for r in usable]
        self._run_menu.configure(values=names)
        if self._current is None or self._current not in usable:
            self._current = self.state.best_run() or usable[-1]
        self._run_menu.set(self._current.name)
        self._describe_model()
        self._build_form()

    def _on_run_change(self, name: str) -> None:
        for run in self.state.runs:
            if run.name == name:
                self._current = run
                break
        self._describe_model()
        self._build_form()

    def _describe_model(self) -> None:
        run = self._current
        if run is None:
            return
        key, value = run.primary_metric()
        from evaluation.metrics import format_metric

        self._model_note.configure(
            text=f"{run.model_label}  |  {key} = {format_metric(key, value)}  |  "
                 f"trained on {run.dataset_name or 'the dataset'}"
        )

    def _build_form(self) -> None:
        for child in self._form_holder.winfo_children():
            child.destroy()
        self._inputs.clear()

        run = self._current
        if run is None or run.X_train is None:
            return
        frame = run.X_train
        if not hasattr(frame, "columns"):
            ctk.CTkLabel(self._form_holder, text="This model's inputs are not named columns.",
                         text_color=("gray45", "gray60")).grid(row=0, column=0, pady=16)
            return

        columns = list(frame.columns)
        if len(columns) > 40:
            info_banner(
                self._form_holder,
                f"This model takes {len(columns)} inputs - too many for a form.\n"
                "Use the Batch prediction tab, or 'Random test row' to try one.",
                kind="info", wraplength=420,
            ).grid(row=0, column=0, columnspan=2, sticky="ew", pady=8, ipady=8, ipadx=8)
            return

        for row, column in enumerate(columns):
            ctk.CTkLabel(self._form_holder, text=str(column), anchor="w",
                         font=ctk.CTkFont(size=11, weight="bold")).grid(
                row=row, column=0, sticky="w", padx=(4, 10), pady=4)

            series = frame[column]
            if pd.api.types.is_numeric_dtype(series):
                entry = ctk.CTkEntry(self._form_holder, width=180)
                default = series.median()
                entry.insert(0, f"{default:.4g}" if pd.notna(default) else "0")
                entry.grid(row=row, column=1, sticky="ew", pady=4, padx=(0, 4))
                self._inputs[column] = ("numeric", entry)
            else:
                values = [str(v) for v in series.dropna().astype(str).value_counts().head(60).index]
                if not values:
                    values = ["missing"]
                menu = ctk.CTkOptionMenu(self._form_holder, values=values, width=180)
                menu.set(values[0])
                menu.grid(row=row, column=1, sticky="ew", pady=4, padx=(0, 4))
                self._inputs[column] = ("categorical", menu)

    def reset_form(self) -> None:
        self._build_form()
        self._prediction_label.configure(text="-")
        self._confidence_label.configure(text="Fill in the form and press Predict.")
        self._proba_plot.clear()

    def fill_random(self) -> None:
        run = self._current
        if run is None or run.X_test is None or not self._inputs:
            messagebox.showinfo("Unavailable", "Load a model with a form-sized input first.")
            return
        row = run.X_test.sample(1).iloc[0]
        for column, (kind, widget) in self._inputs.items():
            if column not in row.index:
                continue
            value = row[column]
            if kind == "numeric":
                widget.delete(0, "end")
                widget.insert(0, "" if pd.isna(value) else f"{float(value):.6g}")
            else:
                text = str(value)
                if text in widget.cget("values"):
                    widget.set(text)
        self.status("Filled the form with a random test row")

    # ------------------------------------------------------------- predicting
    def predict_single(self) -> None:
        run = self._current
        if run is None or run.estimator is None:
            messagebox.showinfo("No model", "Select a trained model first.")
            return
        if not self._inputs:
            messagebox.showinfo("No form", "This model has too many inputs for the form. "
                                           "Use batch prediction instead.")
            return

        values: dict[str, Any] = {}
        for column, (kind, widget) in self._inputs.items():
            raw = widget.get()
            if kind == "numeric":
                try:
                    values[column] = float(raw) if str(raw).strip() else np.nan
                except ValueError:
                    messagebox.showerror("Invalid value",
                                         f"'{raw}' is not a number (column '{column}').")
                    return
            else:
                values[column] = raw

        frame = pd.DataFrame([values])
        if run.X_train is not None and hasattr(run.X_train, "dtypes"):
            for column, dtype in run.X_train.dtypes.items():
                if column in frame.columns and pd.api.types.is_numeric_dtype(dtype):
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame = frame[list(run.X_train.columns)]

        try:
            prediction = run.estimator.predict(frame)[0]
        except Exception as exc:
            self.show_error("Prediction failed", exc)
            return

        if run.task == "regression":
            self._prediction_label.configure(text=f"{float(prediction):,.4f}")
            self._confidence_label.configure(
                text=f"Predicted value of '{run.dataset_name or 'the target'}'."
            )
            self._proba_plot.show_message("Regression models return a value, not probabilities.")
            self.status(f"Predicted {float(prediction):,.4f}")
            return

        self._prediction_label.configure(text=str(prediction))
        probabilities = None
        if hasattr(run.estimator, "predict_proba"):
            try:
                probabilities = run.estimator.predict_proba(frame)[0]
            except Exception:
                probabilities = None

        if probabilities is not None:
            labels = [str(c) for c in (run.class_labels or range(len(probabilities)))]
            confidence = float(np.max(probabilities))
            self._confidence_label.configure(text=f"Confidence: {confidence:.1%}")
            distribution = {label: float(p) for label, p in zip(labels, probabilities)}
            self._proba_plot.show(lambda d=distribution: _probability_figure(d))
        else:
            self._confidence_label.configure(text="This model does not provide probabilities.")
            self._proba_plot.show_message("No probability estimates available for this model.")
        self.status(f"Predicted {prediction}")

    def predict_batch(self) -> None:
        run = self._current
        if run is None or run.estimator is None:
            messagebox.showinfo("No model", "Select a trained model first.")
            return

        from dataio import loaders

        path = filedialog.askopenfilename(title="Load data for prediction",
                                          filetypes=loaders.FILE_TYPES)
        if not path:
            return
        try:
            dataset = loaders.load_any(path)
        except Exception as exc:
            self.show_error("Could not load the file", exc)
            return

        self._predict_frame(dataset.frame, Path(path).name)

    def predict_test_set(self) -> None:
        run = self._current
        if run is None or run.X_test is None:
            messagebox.showinfo("Unavailable", "This run has no test set in memory.")
            return
        frame = run.X_test.copy()
        if run.y_test is not None and run.dataset_name:
            frame = frame.assign(**{"__actual__": np.asarray(run.y_test)})
        self._predict_frame(frame, "the held-out test set")

    def _predict_frame(self, frame: pd.DataFrame, label: str) -> None:
        run = self._current
        assert run is not None

        expected = list(run.X_train.columns) if hasattr(run.X_train, "columns") else []
        actual_column = None
        for candidate in ("__actual__", run.dataset_name):
            if candidate and candidate in frame.columns:
                actual_column = candidate
                break

        target_guess = None
        if expected:
            missing = [c for c in expected if c not in frame.columns]
            extra = [c for c in frame.columns if c not in expected and c != actual_column]
            if missing:
                messagebox.showerror(
                    "Columns do not match",
                    f"{len(missing)} required column(s) are missing from {label}:\n\n"
                    + ", ".join(missing[:12])
                    + ("\n..." if len(missing) > 12 else "")
                    + "\n\nThe file must contain the same feature columns used for training.",
                )
                return
            if extra:
                # A target column left in the file is fine - keep it for scoring.
                for column in extra:
                    if actual_column is None and column not in expected:
                        target_guess = column
                        break
            features = frame[expected]
        else:
            features = frame

        try:
            predictions = run.estimator.predict(features)
        except Exception as exc:
            self.show_error("Prediction failed", exc)
            return

        result = features.copy()
        result.insert(0, "prediction", predictions)

        if hasattr(run.estimator, "predict_proba"):
            try:
                probabilities = run.estimator.predict_proba(features)
                result.insert(1, "confidence", np.max(probabilities, axis=1).round(4))
                labels = run.class_labels or list(range(probabilities.shape[1]))
                for index, class_label in enumerate(labels[: probabilities.shape[1]]):
                    result[f"p({class_label})"] = probabilities[:, index].round(4)
            except Exception:
                pass

        truth_column = actual_column or target_guess
        note = f"Predicted {len(result):,} rows from {label}."
        if truth_column and truth_column in frame.columns:
            truth = frame[truth_column]
            result.insert(1, "actual", truth.to_numpy())
            try:
                scores = _score(run.task, truth, predictions)
                note += "  " + scores
            except Exception:
                pass

        self._batch_result = result
        self._batch_table.set_dataframe(result.head(300))
        self._batch_note.configure(text=note + "  Showing the first 300 rows.")
        self.status(note)

    def export_batch(self) -> None:
        if self._batch_result is None:
            messagebox.showinfo("Nothing to export", "Run a batch prediction first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            title="Export predictions", initialfile="predictions.csv",
        )
        if not path:
            return
        try:
            self._batch_result.to_csv(path, index=False)
        except Exception as exc:
            self.show_error("Export failed", exc)
            return
        messagebox.showinfo("Predictions exported",
                            f"{len(self._batch_result):,} rows written to:\n{path}")

    # ----------------------------------------------------------------- drift
    def check_drift(self) -> None:
        run = self._current
        if run is None or run.X_train is None:
            messagebox.showinfo("No model", "Select a trained model first.")
            return

        from dataio import loaders
        from dataio.profiler import detect_drift

        path = filedialog.askopenfilename(title="Load new data to compare",
                                          filetypes=loaders.FILE_TYPES)
        if not path:
            return
        try:
            dataset = loaders.load_any(path)
        except Exception as exc:
            self.show_error("Could not load the file", exc)
            return

        drift = detect_drift(run.X_train, dataset.frame)
        if drift.empty:
            self._drift_table.clear()
            self._drift_note.configure(text="No overlapping columns to compare.")
            return

        display = drift.copy()
        display["psi"] = display["psi"].round(4)
        self._drift_table.set_dataframe(display)

        shifted = int((drift["status"] == "shifted").sum())
        watch = int((drift["status"] == "watch").sum())
        if shifted:
            message = (f"{shifted} column(s) have shifted (PSI > 0.2) and {watch} need watching. "
                       "The model's assumptions may no longer hold - consider retraining.")
        elif watch:
            message = f"{watch} column(s) show mild drift (PSI 0.1-0.2). Worth monitoring."
        else:
            message = "All compared columns look stable (PSI < 0.1)."
        self._drift_note.configure(text=f"Compared {len(drift)} columns against the training data. {message}")
        self.status(message)

    def refresh_theme(self) -> None:
        self._batch_table.refresh_theme()
        self._drift_table.refresh_theme()
        self._proba_plot.refresh()


def _probability_figure(distribution: dict[str, float]):
    from evaluation import plots

    figure = plots.new_figure((5.0, 3.6))
    ax = figure.add_subplot(111)
    labels = list(distribution)
    values = [distribution[k] for k in labels]
    order = np.argsort(values)

    ax.barh(range(len(order)), [values[i] for i in order],
            color=[plots.PALETTE[i % len(plots.PALETTE)] for i in order])
    ax.set_yticks(range(len(order)), [labels[i][:20] for i in order], fontsize=9)
    for position, index in enumerate(order):
        ax.text(values[index], position, f"  {values[index]:.1%}", va="center",
                fontsize=9, color=plots._THEME["text"])
    ax.set_xlim(0, 1.15)
    plots._style_axes(ax, title="Class probabilities", xlabel="Probability")
    return figure


def _score(task: str, truth, predictions) -> str:
    from evaluation.metrics import compute_metrics, format_metric

    scores = compute_metrics(task, truth, predictions)
    if task == "regression":
        keys = ["r2", "rmse", "mae"]
    else:
        keys = ["accuracy", "f1"]
    parts = [f"{k} = {format_metric(k, scores[k])}" for k in keys if k in scores]
    return ("Scored against the actual column: " + ", ".join(parts)) if parts else ""
