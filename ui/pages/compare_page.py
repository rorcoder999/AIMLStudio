"""Compare page: leaderboard, overlaid charts, ensemble builder and A/B testing."""

from __future__ import annotations

import threading
from tkinter import messagebox
from typing import Any

import customtkinter as ctk
import numpy as np

from evaluation import plots
from evaluation import metrics as metric_utils
from models import ensemble as ensemble_module
from ui.pages.base import Page
from ui.widgets import Card, DataTable, LogPane, PlotFrame, info_banner, option_menu
from utils.config import human_size
from utils.events import RUNS_CHANGED


class ComparePage(Page):
    title = "Compare & Ensemble"
    subtitle = "Rank every run on a shared test set, then combine the best of them."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._tabs = ctk.CTkTabview(self.content)
        self._tabs.grid(row=0, column=0, sticky="nsew")
        for name in ("Leaderboard", "Charts", "Ensemble", "A/B test"):
            self._tabs.add(name)
            self._tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._tabs.tab(name).grid_rowconfigure(0, weight=1)

        self._build_leaderboard(self._tabs.tab("Leaderboard"))
        self._build_charts(self._tabs.tab("Charts"))
        self._build_ensemble(self._tabs.tab("Ensemble"))
        self._build_ab(self._tabs.tab("A/B test"))

        self.bus.subscribe(RUNS_CHANGED, lambda **_: self.on_show())

    # ----------------------------------------------------------- leaderboard
    def _build_leaderboard(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(6, 6), padx=6)

        ctk.CTkLabel(bar, text="Rank by", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._rank_metric = option_menu(bar, ["-"], command=lambda _v: self._render_leaderboard(), width=200)
        self._rank_metric.pack(side="left", padx=8)
        ctk.CTkButton(bar, text="Remove selected", width=140, fg_color=("gray70", "gray30"),
                      command=self.remove_selected).pack(side="left")
        ctk.CTkButton(bar, text="Export comparison PDF", width=180,
                      command=self.export_comparison).pack(side="right")

        self._table = DataTable(parent, height=18, on_select=self._on_select)
        self._table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def _render_leaderboard(self) -> None:
        runs = self.state.runs
        if not runs:
            self._table.clear()
            return

        catalogue = metric_utils.metric_catalogue(runs[0].task)
        keys = [k for k, _, _, _ in catalogue]
        chosen = self._rank_metric.get()
        if chosen not in keys:
            chosen = runs[0].primary_metric()[0]

        reverse = chosen not in metric_utils.LOWER_IS_BETTER

        def sort_value(run: Any) -> float:
            value = run.metrics.get(chosen, float("nan"))
            if not np.isfinite(value):
                return -np.inf if reverse else np.inf
            return float(value)

        ordered = sorted(runs, key=sort_value, reverse=reverse)

        rows = []
        for position, run in enumerate(ordered, start=1):
            row = {
                "#": position,
                "Run": run.name,
                "Model": run.model_label,
            }
            for key, label, _, _ in catalogue[:6]:
                row[label] = metric_utils.format_metric(key, run.metrics.get(key, float("nan")))
            row["Fit (s)"] = f"{run.fit_seconds:.2f}"
            row["Size"] = human_size(run.model_bytes)
            row["Tuned"] = "yes" if run.tuning_summary else "-"
            row["run_id"] = run.run_id
            rows.append(row)

        self._table.set_rows(rows)

    def _on_select(self, row: dict[str, Any]) -> None:
        self._selected_run_id = row.get("run_id")

    def remove_selected(self) -> None:
        run_id = getattr(self, "_selected_run_id", None)
        if not run_id:
            messagebox.showinfo("No run selected", "Click a row in the leaderboard first.")
            return
        run = self.state.get_run(run_id)
        if run and messagebox.askyesno("Remove run", f"Remove '{run.name}' from this session?\n\n"
                                                     "The experiment history keeps its record."):
            self.state.remove_run(run_id)
            self.status(f"Removed {run.name}")

    def export_comparison(self) -> None:
        if not self.require_runs():
            return
        from tkinter import filedialog

        from reporting.pdf_report import build_comparison_report

        path = filedialog.asksaveasfilename(
            defaultextension=".pdf", filetypes=[("PDF", "*.pdf")], title="Export comparison",
            initialfile="model_comparison.pdf",
        )
        if not path:
            return
        try:
            build_comparison_report(self.state, path)
        except Exception as exc:
            self.show_error("Export failed", exc)
            return
        messagebox.showinfo("Comparison exported", f"Written to:\n{path}")

    # ---------------------------------------------------------------- charts
    def _build_charts(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 0))
        ctk.CTkLabel(bar, text="Chart", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._chart_kind = option_menu(
            bar, ["Metric bars", "ROC overlay", "Fit time vs score"],
            command=lambda _v: self._render_chart(), width=200,
        )
        self._chart_kind.pack(side="left", padx=8)
        ctk.CTkLabel(bar, text="Metric", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._chart_metric = option_menu(bar, ["-"], command=lambda _v: self._render_chart(), width=200)
        self._chart_metric.pack(side="left", padx=8)

        self._chart = PlotFrame(parent, placeholder="Train two or more models to compare them.")
        self._chart.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

    def _render_chart(self) -> None:
        runs = self.state.runs
        if not runs:
            self._chart.clear()
            return

        kind = self._chart_kind.get()
        metric = self._chart_metric.get()

        if kind == "ROC overlay":
            self._chart.show(lambda: plots.overlay_roc(runs))
        elif kind == "Fit time vs score":
            self._chart.show(lambda: self._speed_figure(runs, metric))
        else:
            names = [r.name for r in runs]
            values = [r.metrics.get(metric, float("nan")) for r in runs]
            label = metric_utils.metric_label(metric)
            self._chart.show(lambda: plots.metric_comparison(names, values, label))

    @staticmethod
    def _speed_figure(runs: list[Any], metric: str):
        figure = plots.new_figure((6.5, 4.5))
        ax = figure.add_subplot(111)
        for index, run in enumerate(runs):
            value = run.metrics.get(metric, float("nan"))
            if not np.isfinite(value):
                continue
            ax.scatter(run.fit_seconds, value, s=110,
                       color=plots.PALETTE[index % len(plots.PALETTE)], edgecolors="none")
            ax.annotate(run.model_label[:18], (run.fit_seconds, value),
                        textcoords="offset points", xytext=(7, 4), fontsize=8,
                        color=plots._THEME["text"])
        plots._style_axes(ax, title="Accuracy against training cost",
                          xlabel="Fit time (s)", ylabel=metric_utils.metric_label(metric))
        ax.set_xscale("symlog", linthresh=0.1)
        return figure

    # -------------------------------------------------------------- ensemble
    def _build_ensemble(self, parent: Any) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        left = Card(parent, "Base models", "Tick at least two runs to combine.")
        left.grid(row=0, column=0, sticky="nsew", padx=(6, 4), pady=6)
        left.body.grid_rowconfigure(0, weight=1)
        self._members_holder = ctk.CTkScrollableFrame(left.body, fg_color="transparent")
        self._members_holder.grid(row=0, column=0, sticky="nsew")
        self._members_holder.grid_columnconfigure(0, weight=1)
        self._member_boxes: dict[str, ctk.CTkCheckBox] = {}

        right = ctk.CTkFrame(parent, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 6), pady=6)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        config = Card(right, "Ensemble settings")
        config.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        body = config.body

        ctk.CTkLabel(body, text="Method", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=0, column=0, sticky="w")
        self._method = option_menu(
            body, list(ensemble_module.ENSEMBLE_METHODS.values()),
            command=self._on_method_change, width=260,
        )
        self._method.grid(row=1, column=0, sticky="ew", pady=(2, 6))

        self._method_note = ctk.CTkLabel(body, text="", anchor="w", justify="left", wraplength=380,
                                         font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"))
        self._method_note.grid(row=2, column=0, sticky="w", pady=(0, 6))

        ctk.CTkLabel(body, text="Voting / meta-learner", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=3, column=0, sticky="w")
        self._option = option_menu(body, ["soft", "hard"], width=260)
        self._option.grid(row=4, column=0, sticky="ew", pady=(2, 6))

        self._optimise = ctk.CTkSwitch(body, text="Optimise blend weights on the test set",
                                       font=ctk.CTkFont(size=11))
        self._optimise.grid(row=5, column=0, sticky="w", pady=4)

        ctk.CTkButton(body, text="Build ensemble", height=34,
                      command=self.build_ensemble).grid(row=6, column=0, sticky="ew", pady=(8, 0))

        results = Card(right, "Result")
        results.grid(row=1, column=0, sticky="nsew")
        results.body.grid_rowconfigure(0, weight=1)
        self._ensemble_log = LogPane(results.body, height=200)
        self._ensemble_log.grid(row=0, column=0, sticky="nsew")

        self._on_method_change(self._method.get())

    def _on_method_change(self, label: str) -> None:
        key = _key_for(ensemble_module.ENSEMBLE_METHODS, label)
        notes = {
            "voting": "Refits clones of each base pipeline and averages their votes. Soft voting "
                      "averages probabilities and usually beats hard voting.",
            "stacking": "Trains the bases with cross-validation, then fits a meta-learner on their "
                        "out-of-fold predictions. Strongest, but the slowest to build.",
            "blending": "Reuses the already-fitted pipelines and averages them with weights. "
                        "Instant, and shows each model's contribution.",
        }
        self._method_note.configure(text=notes.get(key, ""))

        if key == "voting":
            self._option.configure(values=["soft", "hard"])
            self._option.set("soft")
        elif key == "stacking":
            task = "classification" if self.state.task == "classification" else "regression"
            names = [label for label, _ in ensemble_module.META_LEARNERS[task].values()]
            self._option.configure(values=names)
            self._option.set(names[0])
        else:
            self._option.configure(values=["equal weights"])
            self._option.set("equal weights")

    def _render_members(self) -> None:
        for child in self._members_holder.winfo_children():
            child.destroy()
        self._member_boxes.clear()

        usable = [r for r in self.state.runs if r.estimator is not None and r.task != "clustering"]
        if not usable:
            ctk.CTkLabel(self._members_holder,
                         text="Train at least two models first.\nClustering runs cannot be ensembled.",
                         justify="left", text_color=("gray45", "gray60")).grid(row=0, column=0, pady=16)
            return

        for index, run in enumerate(usable):
            key, value = run.primary_metric()
            box = ctk.CTkCheckBox(
                self._members_holder,
                text=f"{run.name}   ({key} {metric_utils.format_metric(key, value)})",
                font=ctk.CTkFont(size=11),
            )
            box.grid(row=index, column=0, sticky="w", pady=3, padx=4)
            if index < 3:
                box.select()
            self._member_boxes[run.run_id] = box

    def _selected_members(self) -> list[Any]:
        return [
            run for run in self.state.runs
            if run.run_id in self._member_boxes and self._member_boxes[run.run_id].get()
        ]

    def build_ensemble(self) -> None:
        members = self._selected_members()
        if len(members) < 2:
            messagebox.showinfo("Need more models", "Tick at least two base models.")
            return

        method = _key_for(ensemble_module.ENSEMBLE_METHODS, self._method.get())
        task = members[0].task
        reference = members[0]
        if reference.X_train is None or reference.y_train is None:
            messagebox.showinfo("Cannot build",
                                "The base runs no longer hold their training data. Retrain them first.")
            return

        self._ensemble_log.clear()
        self._ensemble_log.write(f"Building a {method} ensemble from {len(members)} models...")
        estimators = [(f"m{i}_{r.model_key}", r.estimator) for i, r in enumerate(members)]

        def work() -> dict[str, Any]:
            if method == "voting":
                model = ensemble_module.build_voting(
                    estimators, task=task, voting=self._option.get())
                model.fit(reference.X_train, reference.y_train)
                weights = None
            elif method == "stacking":
                task_key = "classification" if task == "classification" else "regression"
                lookup = {label: key for key, (label, _) in
                          ensemble_module.META_LEARNERS[task_key].items()}
                model = ensemble_module.build_stacking(
                    estimators, task=task,
                    meta_learner=lookup.get(self._option.get(), "auto"),
                    cv_folds=min(5, max(2, self.state.split.cv_folds)),
                )
                model.fit(reference.X_train, reference.y_train)
                weights = None
            else:
                weights = None
                if self._optimise.get():
                    weights, _ = ensemble_module.optimise_blend_weights(
                        estimators, reference.X_test, reference.y_test, task=task, n_samples=150,
                    )
                model = ensemble_module.BlendEnsemble(estimators, weights=weights, task=task)
                model.fit(reference.X_train, reference.y_train)

            y_pred = model.predict(reference.X_test)
            y_proba = None
            if task == "classification" and hasattr(model, "predict_proba"):
                try:
                    y_proba = model.predict_proba(reference.X_test)
                except Exception:
                    y_proba = None
            scores = metric_utils.compute_metrics(
                task, reference.y_test, y_pred, y_proba=y_proba,
                n_features=len(reference.feature_names),
            )
            return {"model": model, "metrics": scores, "weights": weights,
                    "y_pred": y_pred, "y_proba": y_proba}

        self._run_async(f"Building the {method} ensemble", work,
                        lambda result: self._on_ensemble_done(result, method, members, reference))

    def _on_ensemble_done(self, result: dict[str, Any], method: str,
                          members: list[Any], reference: Any) -> None:
        from utils.state import TrainedRun

        metrics = result["metrics"]
        names = [m.model_label for m in members]
        description = ensemble_module.describe_ensemble(
            method, names, {"voting": self._option.get(), "meta_learner": self._option.get(),
                            "weights": result["weights"], "cv_folds": self.state.split.cv_folds},
        )

        run = TrainedRun(
            run_id=TrainedRun.new_id(),
            name=f"Ensemble ({method})",
            model_key=f"ensemble_{method}",
            model_label=f"{ensemble_module.ENSEMBLE_METHODS[method]} of {len(members)}",
            task=reference.task,
            params={"method": method, "members": names, "weights": result["weights"],
                    "option": self._option.get()},
            metrics=metrics,
            dataset_name=reference.dataset_name,
            feature_names=list(reference.feature_names),
            class_labels=list(reference.class_labels),
            notes=description,
            seed=reference.seed,
            estimator=result["model"],
            X_train=reference.X_train, X_test=reference.X_test,
            y_train=reference.y_train, y_test=reference.y_test,
            y_pred=result["y_pred"], y_proba=result["y_proba"],
        )
        self.state.add_run(run)

        key, value = run.primary_metric()
        self._ensemble_log.write(description, level="ok")
        self._ensemble_log.write(f"Ensemble {key} = {metric_utils.format_metric(key, value)}", level="ok")

        best_base = max(members, key=lambda r: r.metrics.get(key, -np.inf))
        base_value = best_base.metrics.get(key, float("nan"))
        self._ensemble_log.write(
            f"Best single model was {best_base.model_label} at "
            f"{metric_utils.format_metric(key, base_value)}."
        )
        if np.isfinite(base_value) and np.isfinite(value):
            delta = value - base_value
            if key in metric_utils.LOWER_IS_BETTER:
                delta = -delta
            self._ensemble_log.write(
                f"The ensemble {'improves on' if delta > 0 else 'does not beat'} it "
                f"by {abs(delta):.4f}.",
                level="ok" if delta > 0 else "warn",
            )

        if method == "blending" and result["weights"]:
            self._ensemble_log.write("Blend weights:")
            for name, weight in zip(names, result["weights"]):
                self._ensemble_log.write(f"  {name}: {weight:.3f}")

        self.status(f"Ensemble built: {key} = {metric_utils.format_metric(key, value)}")

    # -------------------------------------------------------------- A/B test
    def _build_ab(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        controls = Card(parent, "Statistical comparison",
                        "Tests whether the difference between two models on the shared test set is real.")
        controls.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        body = controls.body
        body.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(body, text="Model A", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w")
        self._model_a = option_menu(body, ["-"], width=280)
        self._model_a.grid(row=1, column=0, sticky="ew", padx=(0, 8))

        ctk.CTkLabel(body, text="Model B", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=1, sticky="w")
        self._model_b = option_menu(body, ["-"], width=280)
        self._model_b.grid(row=1, column=1, sticky="ew")

        ctk.CTkButton(body, text="Run test", width=140, command=self.run_ab_test).grid(
            row=2, column=0, sticky="w", pady=(10, 0))
        ctk.CTkButton(body, text="Bootstrap confidence intervals", width=230,
                      fg_color=("gray70", "gray30"), command=self.run_bootstrap).grid(
            row=2, column=1, sticky="w", pady=(10, 0))

        self._ab_log = LogPane(parent, height=220)
        self._ab_log.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

    def run_ab_test(self) -> None:
        run_a = self._run_named(self._model_a.get())
        run_b = self._run_named(self._model_b.get())
        if run_a is None or run_b is None or run_a is run_b:
            messagebox.showinfo("Pick two models", "Select two different runs to compare.")
            return
        if run_a.y_test is None or run_b.y_test is None:
            messagebox.showinfo("Unavailable", "Both runs need their test predictions in memory.")
            return
        if len(run_a.y_test) != len(run_b.y_test):
            messagebox.showwarning(
                "Different test sets",
                "These runs were evaluated on differently sized test sets, so a paired test is "
                "not valid.\n\nRetrain them with the same split first.",
            )
            return

        result = metric_utils.compare_models_significance(
            run_a.y_test, run_a.y_pred, run_b.y_pred, task=run_a.task)

        self._ab_log.clear()
        self._ab_log.write(f"A: {run_a.name}    B: {run_b.name}")
        self._ab_log.write(f"Test: {result['test']}")
        self._ab_log.write(f"Statistic: {result['statistic']:.4f}    p-value: {result['p_value']:.4f}")
        if "only_a" in result:
            self._ab_log.write(f"A correct where B wrong: {result['only_a']}")
            self._ab_log.write(f"B correct where A wrong: {result['only_b']}")
        self._ab_log.write(
            "The difference is statistically significant at p < 0.05."
            if result["significant"]
            else "No significant difference - the gap is within sampling noise.",
            level="ok" if result["significant"] else "warn",
        )

    def run_bootstrap(self) -> None:
        run = self._run_named(self._model_a.get())
        if run is None or run.y_test is None:
            messagebox.showinfo("Pick a model", "Select a run as Model A first.")
            return

        metric = run.primary_metric()[0]
        self._ab_log.clear()
        self._ab_log.write(f"Bootstrapping {metric} for {run.name} (200 resamples)...")

        def work():
            return metric_utils.bootstrap_metric(
                run.y_test, run.y_pred, task=run.task, metric=metric, n_boot=200, seed=run.seed)

        def done(result):
            point, low, high = result
            self._ab_log.write(f"{metric} = {point:.4f}", level="ok")
            if np.isfinite(low):
                self._ab_log.write(f"95% confidence interval: [{low:.4f}, {high:.4f}]")
                self._ab_log.write(f"Interval width: {high - low:.4f} - a wide interval means the "
                                   "test set is too small to separate close models.")
            else:
                self._ab_log.write("Not enough test data for a stable interval.", level="warn")

        self._run_async("Bootstrapping", work, done)

    def _run_named(self, label: str) -> Any:
        for run in self.state.runs:
            if run.name == label or label.startswith(run.name):
                return run
        return None

    # ---------------------------------------------------------------- shared
    def _run_async(self, message: str, work, on_done) -> None:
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
                self.show_error("Failed", result["error"])
            else:
                on_done(result["value"])

        self.after(120, poll)

    def on_show(self) -> None:
        runs = self.state.runs
        if runs:
            keys = [k for k, _, _, _ in metric_utils.metric_catalogue(runs[0].task)]
            available = [k for k in keys if any(k in r.metrics for r in runs)]
            self._rank_metric.configure(values=available or ["-"])
            if self._rank_metric.get() not in available and available:
                self._rank_metric.set(runs[0].primary_metric()[0])
            self._chart_metric.configure(values=available or ["-"])
            if self._chart_metric.get() not in available and available:
                self._chart_metric.set(runs[0].primary_metric()[0])

            names = [r.name for r in runs]
            self._model_a.configure(values=names)
            self._model_b.configure(values=names)
            if self._model_a.get() not in names:
                self._model_a.set(names[0])
            if self._model_b.get() not in names:
                self._model_b.set(names[min(1, len(names) - 1)])

        self._render_leaderboard()
        self._render_chart()
        self._render_members()
        self.set_subtitle(
            f"{len(runs)} run(s) in this session."
            if runs else "No runs yet - train a few models first."
        )

    def refresh_theme(self) -> None:
        self._table.refresh_theme()
        self._chart.refresh()


def _key_for(mapping: dict[str, str], label: str) -> str:
    for key, value in mapping.items():
        if value == label:
            return key
    return next(iter(mapping))
