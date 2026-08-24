"""Export page: save models and reports, browse experiment history and the registry."""

from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from persistence import project as project_module
from persistence.db import get_database
from ui.pages.base import Page
from ui.widgets import Card, DataTable, LogPane, info_banner, option_menu
from utils import optional
from utils.config import MODELS_DIR, REPORTS_DIR, human_size
from utils.events import RUNS_CHANGED


class ExportPage(Page):
    title = "Export & History"
    subtitle = "Save models, generate reports, and review every experiment recorded on this machine."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._tabs = ctk.CTkTabview(self.content)
        self._tabs.grid(row=0, column=0, sticky="nsew")
        for name in ("Export", "Reports", "Experiment history", "Model registry"):
            self._tabs.add(name)
            self._tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._tabs.tab(name).grid_rowconfigure(0, weight=1)

        self._build_export(self._tabs.tab("Export"))
        self._build_reports(self._tabs.tab("Reports"))
        self._build_history(self._tabs.tab("Experiment history"))
        self._build_registry(self._tabs.tab("Model registry"))

        self.bus.subscribe(RUNS_CHANGED, lambda **_: self.on_show())

    # ---------------------------------------------------------------- export
    def _build_export(self, parent: Any) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)

        card = Card(parent, "Export a trained model")
        card.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        body = card.body
        body.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(body, text="Run", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._run_menu = option_menu(body, ["-"], width=320)
        self._run_menu.grid(row=0, column=1, sticky="w", pady=4)

        ctk.CTkLabel(body, text="Format", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=1, column=0, sticky="w", padx=(0, 8))
        self._format_menu = option_menu(
            body, list(project_module.EXPORT_FORMATS.values()),
            command=self._on_format_change, width=320,
        )
        self._format_menu.grid(row=1, column=1, sticky="w", pady=4)

        self._format_note = ctk.CTkLabel(body, text="", anchor="w", justify="left", wraplength=640,
                                         font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"))
        self._format_note.grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 8))

        self._register = ctk.CTkSwitch(body, text="Add to the model registry",
                                       font=ctk.CTkFont(size=11))
        self._register.select()
        self._register.grid(row=3, column=0, columnspan=2, sticky="w", pady=4)

        buttons = ctk.CTkFrame(body, fg_color="transparent")
        buttons.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ctk.CTkButton(buttons, text="Export model", width=140,
                      command=self.export_model).pack(side="left")
        ctk.CTkButton(buttons, text="Export predictions CSV", width=180,
                      fg_color=("gray70", "gray30"), command=self.export_predictions).pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Save project (.aiml)", width=170,
                      command=self.save_project).pack(side="left")

        self._export_log = LogPane(parent, height=200)
        self._export_log.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._export_log.write(f"Models are written to: {MODELS_DIR}")
        self._export_log.write(f"Reports are written to: {REPORTS_DIR}")

        self._on_format_change(self._format_menu.get())

    def _on_format_change(self, label: str) -> None:
        key = _format_key(label)
        notes = {
            "pkl": "Standard pickle of the whole pipeline, preprocessing included. "
                   "Load with joblib.load(). Requires the same library versions.",
            "joblib": "Compressed pickle - the same content, roughly a third of the size.",
            "h5": "Keras HDF5. Only available for TensorFlow models, and it stores the network "
                  "alone, without the scikit-learn preprocessing.",
            "onnx": "Portable format for cross-language inference. "
                    + ("Available." if optional.has("onnx")
                       else "Needs 'skl2onnx' - " + optional.missing_reason("onnx")),
        }
        self._format_note.configure(text=notes.get(key, ""))

    def _selected_run(self) -> Any:
        name = self._run_menu.get()
        return next((r for r in self.state.runs if r.name == name), None)

    def export_model(self) -> None:
        run = self._selected_run()
        if run is None:
            messagebox.showinfo("No run selected", "Train a model first.")
            return

        fmt = _format_key(self._format_menu.get())
        extension = {"pkl": ".pkl", "joblib": ".joblib", "h5": ".h5", "onnx": ".onnx"}[fmt]
        path = filedialog.asksaveasfilename(
            defaultextension=extension,
            filetypes=[(project_module.EXPORT_FORMATS[fmt], f"*{extension}")],
            initialdir=str(MODELS_DIR),
            initialfile=f"{run.model_key}_{run.run_id}{extension}",
            title="Export model",
        )
        if not path:
            return

        try:
            written, size = project_module.export_model(run, path, fmt=fmt)
        except Exception as exc:
            self.show_error("Export failed", exc)
            self._export_log.write(f"Export failed: {exc}", level="error")
            return

        self._export_log.write(f"Exported {run.name} as {fmt}: {written.name} ({human_size(size)})",
                               level="ok")

        if self._register.get():
            try:
                get_database().register_model(
                    name=run.name, file_path=str(written), file_format=fmt, file_bytes=size,
                    run=run, dataset_name=run.dataset_name,
                )
                self._export_log.write("Added to the model registry.", level="ok")
                self._render_registry()
            except Exception as exc:
                self._export_log.write(f"Could not register the model: {exc}", level="warn")

        messagebox.showinfo("Model exported", f"{written.name}\n{human_size(size)}")
        self.status(f"Exported {run.name} ({human_size(size)})")

    def export_predictions(self) -> None:
        run = self._selected_run()
        if run is None:
            messagebox.showinfo("No run selected", "Train a model first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialfile=f"{run.model_key}_predictions.csv", title="Export test predictions",
        )
        if not path:
            return
        try:
            written = project_module.export_predictions(run, path)
        except Exception as exc:
            self.show_error("Export failed", exc)
            return
        self._export_log.write(f"Test predictions written to {Path(written).name}", level="ok")
        messagebox.showinfo("Predictions exported", str(written))

    def save_project(self) -> None:
        if self.state.dataset is None:
            messagebox.showinfo("Nothing to save", "Load a dataset first.")
            return
        from utils.config import PROJECTS_DIR, PROJECT_EXTENSION

        path = filedialog.asksaveasfilename(
            defaultextension=PROJECT_EXTENSION,
            filetypes=[("AI/ML Studio project", f"*{PROJECT_EXTENSION}")],
            initialdir=str(PROJECTS_DIR),
            initialfile=f"{self.state.dataset.name.replace(' ', '_')}{PROJECT_EXTENSION}",
            title="Save project",
        )
        if not path:
            return
        try:
            written = project_module.save_project(self.state, path)
        except Exception as exc:
            self.show_error("Could not save the project", exc)
            return
        size = written.stat().st_size
        self._export_log.write(
            f"Project saved: {written.name} ({human_size(size)}) with {len(self.state.runs)} run(s)",
            level="ok",
        )
        self.state.settings.remember_project(str(written))
        messagebox.showinfo("Project saved", f"{written.name}\n{human_size(size)}")
        self.status(f"Project saved to {written.name}")

    # --------------------------------------------------------------- reports
    def _build_reports(self, parent: Any) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)

        card = Card(parent, "Generate a report",
                    "Charts are rendered on a light background and embedded in the file.")
        card.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        body = card.body

        ctk.CTkLabel(body, text="Sections to include", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=0, column=0, sticky="w")
        sections = ctk.CTkFrame(body, fg_color="transparent")
        sections.grid(row=1, column=0, sticky="ew", pady=(4, 10))
        self._sections: dict[str, ctk.CTkCheckBox] = {}
        for index, (key, label) in enumerate([
            ("summary", "Summary"), ("data", "Dataset"), ("model", "Model & pipeline"),
            ("evaluation", "Metrics"), ("plots", "Charts"), ("predictions", "Sample predictions"),
            ("environment", "Environment"),
        ]):
            box = ctk.CTkCheckBox(sections, text=label, font=ctk.CTkFont(size=11))
            box.select()
            box.grid(row=index // 4, column=index % 4, sticky="w", padx=6, pady=3)
            self._sections[key] = box

        buttons = ctk.CTkFrame(body, fg_color="transparent")
        buttons.grid(row=2, column=0, sticky="ew")
        ctk.CTkButton(buttons, text="PDF report", width=140, command=self.export_pdf).pack(side="left")
        ctk.CTkButton(buttons, text="HTML report", width=140,
                      command=self.export_html).pack(side="left", padx=6)
        ctk.CTkButton(buttons, text="Jupyter notebook", width=160,
                      command=self.export_notebook).pack(side="left")

        if not optional.has("reportlab"):
            info_banner(body, optional.missing_reason("reportlab")
                        + "  HTML and notebook export still work.", kind="warn").grid(
                row=3, column=0, sticky="ew", pady=(10, 0), ipady=6, ipadx=8)

        self._report_log = LogPane(parent, height=200)
        self._report_log.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _section_flags(self) -> dict[str, bool]:
        return {key: bool(box.get()) for key, box in self._sections.items()}

    def export_pdf(self) -> None:
        if not self.require_runs():
            return
        from reporting.pdf_report import build_report

        path = filedialog.asksaveasfilename(
            defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
            initialdir=str(REPORTS_DIR), initialfile="experiment_report.pdf", title="Export PDF report",
        )
        if not path:
            return
        self._generate(lambda: build_report(
            self.state, path, run=self._selected_run(), include_sections=self._section_flags(),
        ), "PDF report")

    def export_html(self) -> None:
        if not self.require_runs():
            return
        from reporting.notebook_export import export_html

        path = filedialog.asksaveasfilename(
            defaultextension=".html", filetypes=[("HTML", "*.html")],
            initialdir=str(REPORTS_DIR), initialfile="experiment_report.html", title="Export HTML report",
        )
        if not path:
            return
        self._generate(lambda: export_html(self.state, path, run=self._selected_run()), "HTML report")

    def export_notebook(self) -> None:
        if not self.require_runs():
            return
        from reporting.notebook_export import export_notebook

        path = filedialog.asksaveasfilename(
            defaultextension=".ipynb", filetypes=[("Jupyter notebook", "*.ipynb")],
            initialdir=str(REPORTS_DIR), initialfile="experiment.ipynb", title="Export notebook",
        )
        if not path:
            return
        self._generate(lambda: export_notebook(self.state, path, run=self._selected_run()), "Notebook")

    def _generate(self, work, label: str) -> None:
        self.status(f"Generating the {label}...")
        try:
            written = work()
        except Exception as exc:
            self.show_error(f"{label} failed", exc)
            self._report_log.write(f"{label} failed: {exc}", level="error")
            return
        size = Path(written).stat().st_size
        self._report_log.write(f"{label} written: {Path(written).name} ({human_size(size)})", level="ok")
        messagebox.showinfo(f"{label} ready", f"{Path(written).name}\n{human_size(size)}")
        self.status(f"{label} written to {Path(written).name}")

    # --------------------------------------------------------------- history
    def _build_history(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))
        ctk.CTkButton(bar, text="Refresh", width=100, command=self._render_history).pack(side="left")
        ctk.CTkButton(bar, text="Delete selected", width=140, fg_color=("gray70", "gray30"),
                      command=self.delete_experiment).pack(side="left", padx=6)
        self._history_stats = ctk.CTkLabel(bar, text="", anchor="e", font=ctk.CTkFont(size=11),
                                           text_color=("gray45", "gray60"))
        self._history_stats.pack(side="right")

        self._history_table = DataTable(parent, height=18, on_select=self._on_history_select)
        self._history_table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _render_history(self) -> None:
        try:
            database = get_database()
            experiments = database.list_experiments()
            statistics = database.statistics()
        except Exception as exc:
            self._history_table.clear()
            self._history_stats.configure(text=f"Database unavailable: {exc}")
            return

        self._history_table.set_rows([e.as_row() for e in experiments])
        self._history_stats.configure(
            text=f"{statistics['experiments']} experiments  |  {statistics['runs']} runs  |  "
                 f"{statistics['registered_models']} registered models"
        )

    def _on_history_select(self, row: dict[str, Any]) -> None:
        self._selected_experiment = row.get("ID")

    def delete_experiment(self) -> None:
        experiment_id = getattr(self, "_selected_experiment", None)
        if not experiment_id:
            messagebox.showinfo("Nothing selected", "Click an experiment row first.")
            return
        if not messagebox.askyesno("Delete experiment",
                                   f"Delete experiment #{experiment_id} and all of its runs "
                                   "from the history?\n\nExported model files are not touched."):
            return
        try:
            get_database().delete_experiment(int(experiment_id))
        except Exception as exc:
            self.show_error("Could not delete", exc)
            return
        self._render_history()
        self.status(f"Deleted experiment #{experiment_id}")

    # -------------------------------------------------------------- registry
    def _build_registry(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))
        ctk.CTkButton(bar, text="Refresh", width=100, command=self._render_registry).pack(side="left")
        ctk.CTkButton(bar, text="Load selected model", width=170,
                      command=self.load_registered).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Remove entry", width=130, fg_color=("gray70", "gray30"),
                      command=self.delete_registered).pack(side="left")

        self._registry_table = DataTable(parent, height=18, on_select=self._on_registry_select)
        self._registry_table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _render_registry(self) -> None:
        try:
            entries = get_database().list_models()
        except Exception as exc:
            self._registry_table.clear()
            self.status(f"Registry unavailable: {exc}")
            return
        self._registry_table.set_rows([e.as_row() for e in entries])

    def _on_registry_select(self, row: dict[str, Any]) -> None:
        self._selected_model_id = row.get("ID")

    def load_registered(self) -> None:
        model_id = getattr(self, "_selected_model_id", None)
        if not model_id:
            messagebox.showinfo("Nothing selected", "Click a registry row first.")
            return

        entry = next((e for e in get_database().list_models() if e.id == int(model_id)), None)
        if entry is None:
            messagebox.showerror("Not found", "That registry entry no longer exists.")
            return
        path = Path(entry.file_path)
        if not path.exists():
            messagebox.showerror("File missing", f"The model file is gone:\n{path}")
            return
        if entry.file_format not in {"pkl", "joblib"}:
            messagebox.showinfo(
                "Cannot load",
                f"Only .pkl and .joblib models can be loaded back into the studio.\n"
                f"This entry is {entry.file_format}.",
            )
            return

        import json

        import joblib

        from utils.state import TrainedRun

        try:
            estimator = joblib.load(path)
        except Exception as exc:
            self.show_error("Could not load the model", exc)
            return

        run = TrainedRun(
            run_id=TrainedRun.new_id(),
            name=f"{entry.name} (loaded)",
            model_key=entry.model_key or "loaded",
            model_label=entry.model_label or "Loaded model",
            task=entry.task or self.state.task,
            params=json.loads(entry.params_json or "{}"),
            metrics=json.loads(entry.metrics_json or "{}"),
            dataset_name=entry.dataset_name or "",
            feature_names=json.loads(entry.feature_names_json or "[]"),
            class_labels=json.loads(entry.class_labels_json or "[]"),
            notes=f"Loaded from the registry: {path.name}",
            estimator=estimator,
        )
        self.state.add_run(run)
        messagebox.showinfo(
            "Model loaded",
            f"'{run.name}' is now available on the Predict page.\n\n"
            "It has no training data attached, so evaluation charts and the input form "
            "are unavailable - batch prediction works.",
        )
        self.status(f"Loaded {run.name} from the registry")

    def delete_registered(self) -> None:
        model_id = getattr(self, "_selected_model_id", None)
        if not model_id:
            messagebox.showinfo("Nothing selected", "Click a registry row first.")
            return
        remove_file = messagebox.askyesnocancel(
            "Remove entry",
            "Also delete the model file from disk?\n\n"
            "Yes = delete the file too\nNo = keep the file, remove the entry only",
        )
        if remove_file is None:
            return
        try:
            get_database().delete_model(int(model_id), remove_file=bool(remove_file))
        except Exception as exc:
            self.show_error("Could not remove", exc)
            return
        self._render_registry()
        self.status("Registry entry removed")

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        names = [r.name for r in self.state.runs]
        self._run_menu.configure(values=names or ["-"])
        if names and self._run_menu.get() not in names:
            best = self.state.best_run()
            self._run_menu.set(best.name if best else names[-1])
        self._render_history()
        self._render_registry()

    def refresh_theme(self) -> None:
        for table in (self._history_table, self._registry_table):
            table.refresh_theme()


def _format_key(label: str) -> str:
    for key, text in project_module.EXPORT_FORMATS.items():
        if text == label:
            return key
    return "pkl"
