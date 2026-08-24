"""Evaluate page: metrics, diagnostic charts, explanations and threshold tuning."""

from __future__ import annotations

import threading
from tkinter import messagebox
from typing import Any

import customtkinter as ctk
import numpy as np

from evaluation import explain, plots
from evaluation import metrics as metric_utils
from ui.pages.base import Page
from ui.widgets import Card, DataTable, LogPane, PlotFrame, StatBadge, info_banner, option_menu
from utils import optional
from utils.events import RUNS_CHANGED, RUN_FINISHED

CLASSIFICATION_TABS = ["Confusion", "ROC", "Precision-Recall", "Calibration", "Threshold",
                       "Importance", "Learning curve"]
REGRESSION_TABS = ["Predicted vs actual", "Residuals", "Q-Q plot", "Importance", "Learning curve"]
CLUSTERING_TABS = ["Clusters", "Importance"]


class EvaluatePage(Page):
    title = "Evaluate"
    subtitle = "Every number here comes from the held-out test set, which no fitting step ever saw."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=3)
        self.content.grid_rowconfigure(0, weight=0)     # selector bar stays compact
        self.content.grid_rowconfigure(1, weight=1)

        selector = ctk.CTkFrame(self.content, fg_color="transparent")
        selector.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(selector, text="Run", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._run_menu = option_menu(selector, ["-"], command=self._on_run_change, width=300)
        self._run_menu.pack(side="left", padx=8)
        ctk.CTkButton(selector, text="Explain with SHAP", width=150,
                      command=self.run_shap).pack(side="left", padx=4)
        ctk.CTkButton(selector, text="Permutation importance", width=180,
                      fg_color=("gray70", "gray30"), command=self.run_permutation).pack(side="left")
        ctk.CTkButton(selector, text="Partial dependence", width=160,
                      fg_color=("gray70", "gray30"), command=self.run_pdp).pack(side="left", padx=4)

        left = ctk.CTkFrame(self.content, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        badges = ctk.CTkFrame(left, fg_color="transparent")
        badges.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._badges = {}
        for index, key in enumerate(("Headline", "Fit time", "Inference")):
            badge = StatBadge(badges, key)
            badge.grid(row=0, column=index, padx=(0, 8), sticky="ew")
            badges.grid_columnconfigure(index, weight=1)
            self._badges[key] = badge

        metrics_card = Card(left, "Metrics")
        metrics_card.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        metrics_card.body.grid_rowconfigure(0, weight=1)
        self._metrics_table = DataTable(metrics_card.body, height=11)
        self._metrics_table.grid(row=0, column=0, sticky="nsew")

        detail_card = Card(left, "Detail")
        detail_card.grid(row=2, column=0, sticky="nsew")
        detail_card.body.grid_rowconfigure(0, weight=1)
        self._detail_tabs = ctk.CTkTabview(detail_card.body)
        self._detail_tabs.grid(row=0, column=0, sticky="nsew")
        for name in ("Per class", "Cross-validation", "Notes"):
            self._detail_tabs.add(name)
            self._detail_tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._detail_tabs.tab(name).grid_rowconfigure(0, weight=1)

        self._per_class = DataTable(self._detail_tabs.tab("Per class"), height=8)
        self._per_class.grid(row=0, column=0, sticky="nsew")
        self._cv_table = DataTable(self._detail_tabs.tab("Cross-validation"), height=8)
        self._cv_table.grid(row=0, column=0, sticky="nsew")
        self._notes = LogPane(self._detail_tabs.tab("Notes"), height=140)
        self._notes.grid(row=0, column=0, sticky="nsew")

        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        self._tab_container = right
        self._plot_tabs: Any = None
        self._rebuild_tabs(CLASSIFICATION_TABS)

        self._current: Any = None
        self.bus.subscribe(RUNS_CHANGED, lambda **_: self.on_show())
        self.bus.subscribe(RUN_FINISHED, lambda **_: self.on_show())

    def _rebuild_tabs(self, names: list[str]) -> None:
        from ui.widgets import PlotTabs

        if self._plot_tabs is not None:
            self._plot_tabs.destroy()
        self._plot_tabs = PlotTabs(self._tab_container, names)
        self._plot_tabs.grid(row=0, column=0, sticky="nsew")
        self._tab_names = names

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        runs = self.state.runs
        if not runs:
            self._run_menu.configure(values=["-"])
            self._run_menu.set("-")
            self._metrics_table.clear()
            self._per_class.clear()
            self._cv_table.clear()
            if self._plot_tabs:
                self._plot_tabs.clear_all("Train a model to see its evaluation charts.")
            for badge in self._badges.values():
                badge.set("-")
            return

        labels = [self._label_for(r) for r in runs]
        self._run_menu.configure(values=labels)
        current = self._current
        if current is None or current not in runs:
            current = self.state.best_run() or runs[-1]
        self._run_menu.set(self._label_for(current))
        self._show_run(current)

    @staticmethod
    def _label_for(run: Any) -> str:
        key, value = run.primary_metric()
        return f"{run.name}  [{key} {metric_utils.format_metric(key, value)}]"

    def _on_run_change(self, label: str) -> None:
        for run in self.state.runs:
            if self._label_for(run) == label:
                self._show_run(run)
                return

    def _show_run(self, run: Any) -> None:
        self._current = run
        self.set_subtitle(
            f"{run.model_label} on {run.dataset_name or 'the dataset'} - "
            f"{len(run.feature_names)} features, seed {run.seed}"
        )

        key, value = run.primary_metric()
        self._badges["Headline"].set(f"{key} {metric_utils.format_metric(key, value)}")
        self._badges["Fit time"].set(f"{run.fit_seconds:.2f}s")
        rows = len(run.X_test) if run.X_test is not None else 0
        self._badges["Inference"].set(
            f"{run.predict_seconds / rows * 1000:.2f} ms/row" if rows and run.predict_seconds else "-"
        )

        catalogue = metric_utils.metric_catalogue(run.task)
        self._metrics_table.set_rows([
            {
                "Metric": label,
                "Value": metric_utils.format_metric(metric_key, run.metrics[metric_key]),
                "Better": "higher" if higher else "lower",
            }
            for metric_key, label, higher, _ in catalogue if metric_key in run.metrics
        ])

        if run.task == "classification" and run.y_test is not None:
            self._per_class.set_rows(
                metric_utils.per_class_report(run.y_test, run.y_pred, labels=run.class_labels or None)
            )
        else:
            self._per_class.clear()

        if run.cv_scores:
            self._cv_table.set_rows([
                {
                    "Metric": name,
                    "Mean": f"{np.nanmean(values):.4f}",
                    "Std": f"{np.nanstd(values):.4f}",
                    "Min": f"{np.nanmin(values):.4f}",
                    "Max": f"{np.nanmax(values):.4f}",
                    "Folds": len(values),
                }
                for name, values in run.cv_scores.items() if values
            ])
        else:
            self._cv_table.clear()

        self._render_notes(run)

        wanted = {
            "classification": CLASSIFICATION_TABS,
            "regression": REGRESSION_TABS,
            "clustering": CLUSTERING_TABS,
        }.get(run.task, CLASSIFICATION_TABS)
        if wanted != getattr(self, "_tab_names", None):
            self._rebuild_tabs(wanted)
        self._wire_plots(run)

    def _render_notes(self, run: Any) -> None:
        self._notes.clear()
        self._notes.write(f"Run: {run.name}")
        self._notes.write(f"Model: {run.model_label}  ({run.model_key})")
        self._notes.write(f"Hyperparameters: {run.params}")
        if run.tuning_summary:
            summary = run.tuning_summary
            self._notes.write(
                f"Search: {summary.get('strategy')} over {summary.get('n_candidates')} candidates, "
                f"best CV {summary.get('best_score', float('nan')):.4f}"
            )
            self._notes.write(f"Best parameters: {summary.get('best_params')}")
        self._notes.write(f"Peak memory during fit: {run.peak_memory_mb:.1f} MB")
        from utils.config import human_size

        self._notes.write(f"Serialized size: {human_size(run.model_bytes)}")

        if run.task == "classification" and run.metrics.get("accuracy") is not None:
            distribution = {}
            if run.y_test is not None:
                values, counts = np.unique(np.asarray(run.y_test), return_counts=True)
                distribution = dict(zip(values.tolist(), counts.tolist()))
            if distribution:
                majority = max(distribution.values()) / sum(distribution.values())
                self._notes.write(
                    f"Always predicting the majority class would score {majority:.4f} accuracy - "
                    f"this model scores {run.metrics['accuracy']:.4f}.",
                    level="warn" if run.metrics["accuracy"] <= majority + 0.01 else "ok",
                )

    def _wire_plots(self, run: Any) -> None:
        tabs = self._plot_tabs
        assert tabs is not None

        if run.task == "classification" and run.y_test is not None:
            matrix, classes = metric_utils.confusion(
                run.y_test, run.y_pred, labels=run.class_labels or None)
            tabs.set_builder("Confusion", lambda: plots.confusion_matrix(matrix, classes))

            if run.y_proba is not None:
                tabs.set_builder("ROC", lambda: plots.roc_curves(run.y_test, run.y_proba, classes))
                tabs.set_builder("Precision-Recall",
                                 lambda: plots.precision_recall_curves(run.y_test, run.y_proba, classes))
                tabs.set_builder("Calibration",
                                 lambda: plots.calibration_plot(run.y_test, run.y_proba, classes))
                if len(classes) == 2:
                    sweep = metric_utils.threshold_sweep(
                        run.y_test, run.y_proba[:, 1], positive_label=classes[1])
                    best, score = metric_utils.best_threshold(sweep, "f1")
                    tabs.set_builder("Threshold", lambda: plots.threshold_plot(sweep, best=best))
                    self._notes.write(
                        f"Best F1 threshold is {best:.2f} (F1 {score:.4f}) versus the default 0.50.",
                        level="ok",
                    )
                else:
                    tabs.show_message("Threshold",
                                      "Threshold tuning applies to binary classification only.")
            else:
                for name in ("ROC", "Precision-Recall", "Calibration", "Threshold"):
                    tabs.show_message(name, f"{run.model_label} does not produce class probabilities.")

        elif run.task == "regression" and run.y_test is not None:
            tabs.set_builder("Predicted vs actual",
                             lambda: plots.prediction_scatter(run.y_test, run.y_pred))
            tabs.set_builder("Residuals", lambda: plots.residual_plot(run.y_test, run.y_pred))
            tabs.set_builder("Q-Q plot", lambda: plots.qq_plot(run.y_test, run.y_pred))

        elif run.task == "clustering":
            from preprocessing.pipeline import transform_only

            def cluster_figure():
                points = transform_only(run.estimator, run.X_train)
                return plots.cluster_scatter(points, run.y_pred)

            tabs.set_builder("Clusters", cluster_figure)

        importance = explain.native_importance(run) if run.estimator is not None else None
        if importance is not None:
            names, values = importance
            tabs.set_builder("Importance",
                             lambda: plots.feature_importance(names, values,
                                                              title="Feature importance (model native)"))
        else:
            tabs.show_message(
                "Importance",
                f"{run.model_label} exposes no built-in importances.\n\n"
                "Use 'Permutation importance' or 'Explain with SHAP' above.",
            )

        if "Learning curve" in getattr(self, "_tab_names", []):
            if run.history.get("lc_sizes"):
                tabs.set_builder("Learning curve", lambda: plots.learning_curve(run.history))
            else:
                tabs.show_message(
                    "Learning curve",
                    "No learning curve was recorded.\n\n"
                    "Tick 'Compute learning curve' on the Train page before training.",
                )

    # ---------------------------------------------------------- explanations
    def run_shap(self) -> None:
        run = self._current
        if run is None or run.estimator is None:
            messagebox.showinfo("No run selected", "Train or select a run first.")
            return
        if not optional.has("shap"):
            messagebox.showwarning("SHAP unavailable", optional.missing_reason("shap"))
            return
        self._run_async(
            "Computing SHAP values",
            lambda: explain.shap_values(run, time_budget=self.state.settings.shap_time_budget),
            self._on_shap_done,
        )

    def _on_shap_done(self, result: Any) -> None:
        self._plot_tabs.set_builder("Importance", lambda: explain.shap_summary_figure(result))
        if "Importance" in self._tab_names:
            self._plot_tabs.set("Importance")     # bring the tab forward
        self._notes.write(
            f"SHAP computed with {result['explainer']} on {len(result['data'])} samples "
            f"in {result['elapsed']:.1f}s.", level="ok",
        )
        for line in explain.shap_force_text(result, 0):
            self._notes.write(line)
        self.status("SHAP explanation ready")

    def run_permutation(self) -> None:
        run = self._current
        if run is None or run.estimator is None:
            messagebox.showinfo("No run selected", "Train or select a run first.")
            return
        self._run_async(
            "Computing permutation importance",
            lambda: explain.permutation_scores(run, n_repeats=8),
            self._on_permutation_done,
        )

    def _on_permutation_done(self, result: Any) -> None:
        names, means, stds = result
        self._plot_tabs.set_builder(
            "Importance",
            lambda: plots.feature_importance(names, means, errors=stds,
                                             title="Permutation importance (test set)"),
        )
        if "Importance" in self._tab_names:
            self._plot_tabs.set("Importance")
        order = np.argsort(np.abs(means))[::-1][:5]
        self._notes.write("Top features by permutation importance:", level="ok")
        for index in order:
            self._notes.write(f"  {names[index]}: {means[index]:.4f} +/- {stds[index]:.4f}")
        self.status("Permutation importance ready")

    def run_pdp(self) -> None:
        run = self._current
        if run is None or run.estimator is None or run.X_train is None:
            messagebox.showinfo("No run selected", "Train or select a run first.")
            return

        columns = list(run.X_train.columns) if hasattr(run.X_train, "columns") else []
        if not columns:
            messagebox.showinfo("Unavailable", "This run has no named input columns.")
            return

        dialog = _FeaturePickerDialog(self, columns)
        self.wait_window(dialog)
        if not dialog.result:
            return
        features = dialog.result

        self._run_async(
            f"Computing partial dependence for {', '.join(features)}",
            lambda: explain.partial_dependence_figure(run, features),
            self._on_pdp_done,
        )

    def _on_pdp_done(self, figure: Any) -> None:
        window = ctk.CTkToplevel(self)
        window.title("Partial dependence")
        window.geometry("760x560")
        window.transient(self.winfo_toplevel())
        frame = PlotFrame(window)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        frame.show(figure)
        self.status("Partial dependence ready")

    def _run_async(self, message: str, work, on_done) -> None:
        """Run a slow explanation off the UI thread, with a modal progress dialog."""
        self.status(message + "...")
        dialog = ctk.CTkToplevel(self)
        dialog.title("Working")
        dialog.geometry("360x110")
        dialog.transient(self.winfo_toplevel())
        dialog.grab_set()
        ctk.CTkLabel(dialog, text=message + "...", wraplength=320, justify="center").pack(pady=14)
        bar = ctk.CTkProgressBar(dialog, width=280, mode="indeterminate")
        bar.pack(pady=4)
        bar.start()

        result: dict[str, Any] = {}

        def run() -> None:
            try:
                result["value"] = work()
            except Exception as exc:
                result["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def poll() -> None:
            if thread.is_alive():
                self.after(120, poll)
                return
            bar.stop()
            dialog.grab_release()
            dialog.destroy()
            if "error" in result:
                self.show_error("Explanation failed", result["error"])
            else:
                on_done(result["value"])

        self.after(120, poll)

    def refresh_theme(self) -> None:
        for table in (self._metrics_table, self._per_class, self._cv_table):
            table.refresh_theme()
        if self._plot_tabs is not None:
            self._plot_tabs.refresh_theme()


class _FeaturePickerDialog(ctk.CTkToplevel):
    """Choose one feature (1-D PDP) or two (2-D contour)."""

    def __init__(self, master: Any, columns: list[str]) -> None:
        super().__init__(master)
        self.title("Partial dependence")
        self.geometry("380x250")
        self.transient(master.winfo_toplevel())
        self.grab_set()
        self.result: list[str] | None = None

        ctk.CTkLabel(self, text="Partial dependence",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(pady=(14, 2))
        ctk.CTkLabel(self, text="Shows how the prediction changes as a feature varies, "
                               "averaging over everything else.",
                     wraplength=330, justify="center", font=ctk.CTkFont(size=11),
                     text_color=("gray40", "gray60")).pack(pady=(0, 10))

        ctk.CTkLabel(self, text="Feature").pack()
        self._first = ctk.CTkOptionMenu(self, values=columns, width=280)
        self._first.pack(pady=(2, 8))

        ctk.CTkLabel(self, text="Second feature (optional, gives a 2-D contour)").pack()
        self._second = ctk.CTkOptionMenu(self, values=["(none)"] + columns, width=280)
        self._second.set("(none)")
        self._second.pack(pady=(2, 10))

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(pady=6)
        ctk.CTkButton(buttons, text="Plot", width=100, command=self._accept).pack(side="left", padx=5)
        ctk.CTkButton(buttons, text="Cancel", width=100, fg_color=("gray70", "gray30"),
                      command=self.destroy).pack(side="left", padx=5)

    def _accept(self) -> None:
        features = [self._first.get()]
        if self._second.get() != "(none)" and self._second.get() != self._first.get():
            features.append(self._second.get())
        self.result = features
        self.destroy()
