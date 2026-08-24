"""Train page: split settings, live progress, interruption, batch and AutoML runs."""

from __future__ import annotations

import time
from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from evaluation import plots
from models import registry
from preprocessing import splitting
from ui.pages.base import Page
from ui.widgets import Card, LogPane, PlotFrame, StatBadge, info_banner, option_menu
from utils.events import RUN_FINISHED, RUNS_CHANGED

POLL_MS = 120


class TrainPage(Page):
    title = "Train"
    subtitle = "Configure the split, then train. Training runs on a worker thread so the app stays responsive."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=3)
        self.content.grid_rowconfigure(0, weight=1)

        self._job: Any = None
        self._experiment_id: int | None = None
        self._started_at = 0.0

        self._build_left()
        self._build_right()

    # ----------------------------------------------------------------- left
    def _build_left(self) -> None:
        left = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.grid_columnconfigure(0, weight=1)

        split_card = Card(left, "Train / test split")
        split_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        body = split_card.body

        self._split_caption = ctk.CTkLabel(body, text="", anchor="w",
                                           font=ctk.CTkFont(size=11, weight="bold"))
        self._split_caption.grid(row=0, column=0, sticky="w")
        self._split_slider = ctk.CTkSlider(body, from_=0.05, to=0.5, number_of_steps=45,
                                           command=self._on_split_change)
        self._split_slider.set(self.state.split.test_size)
        self._split_slider.grid(row=1, column=0, sticky="ew", pady=(2, 8))

        self._stratify = ctk.CTkSwitch(body, text="Stratified split (keep class ratios)",
                                       command=self._on_toggle, font=ctk.CTkFont(size=11))
        self._stratify.grid(row=2, column=0, sticky="w", pady=2)
        self._time_based = ctk.CTkSwitch(body, text="Chronological split (time series)",
                                         command=self._on_toggle, font=ctk.CTkFont(size=11))
        self._time_based.grid(row=3, column=0, sticky="w", pady=2)
        self._shuffle = ctk.CTkSwitch(body, text="Shuffle before splitting",
                                      command=self._on_toggle, font=ctk.CTkFont(size=11))
        self._shuffle.grid(row=4, column=0, sticky="w", pady=2)

        cv_card = Card(left, "Cross-validation")
        cv_card.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        body = cv_card.body
        self._use_cv = ctk.CTkSwitch(body, text="Cross-validate after fitting",
                                     command=self._on_toggle, font=ctk.CTkFont(size=11))
        self._use_cv.grid(row=0, column=0, sticky="w", pady=(0, 6))
        self._cv_method = option_menu(
            body, list(splitting.CV_METHODS.values()),
            initial=splitting.CV_METHODS.get(self.state.split.cv_method, "K-Fold"),
            command=self._on_cv_method, width=280,
        )
        self._cv_method.grid(row=1, column=0, sticky="ew", pady=2)
        self._folds_caption = ctk.CTkLabel(body, text="", anchor="w", font=ctk.CTkFont(size=11))
        self._folds_caption.grid(row=2, column=0, sticky="w", pady=(6, 0))
        self._folds = ctk.CTkSlider(body, from_=2, to=10, number_of_steps=8,
                                    command=self._on_folds_change)
        self._folds.set(self.state.split.cv_folds)
        self._folds.grid(row=3, column=0, sticky="ew", pady=(2, 0))

        options_card = Card(left, "Run options")
        options_card.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        body = options_card.body
        self._learning_curve = ctk.CTkSwitch(
            body, text="Compute learning curve (slower)", font=ctk.CTkFont(size=11))
        self._learning_curve.grid(row=0, column=0, sticky="w", pady=2)
        self._save_to_db = ctk.CTkSwitch(body, text="Record in experiment history",
                                         font=ctk.CTkFont(size=11))
        self._save_to_db.select()
        self._save_to_db.grid(row=1, column=0, sticky="w", pady=2)

        ctk.CTkLabel(body, text="Run name", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=2, column=0, sticky="w", pady=(8, 2))
        self._run_name = ctk.CTkEntry(body, placeholder_text="auto (model name)")
        self._run_name.grid(row=3, column=0, sticky="ew")

        buttons = Card(left, "Actions")
        buttons.grid(row=3, column=0, sticky="ew")
        body = buttons.body
        self._train_button = ctk.CTkButton(
            body, text="Start training", height=40,
            font=ctk.CTkFont(size=14, weight="bold"), command=self.start_training,
        )
        self._train_button.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self._stop_button = ctk.CTkButton(
            body, text="Interrupt", height=32, state="disabled",
            fg_color=("#C0392B", "#A93226"), hover_color=("#A93226", "#8B2A20"),
            command=self.stop_training,
        )
        self._stop_button.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        ctk.CTkButton(body, text="Train all suitable models (batch)", height=32,
                      fg_color=("gray70", "gray30"), command=self.start_batch).grid(
            row=2, column=0, sticky="ew", pady=2)
        ctk.CTkButton(body, text="Run AutoML leaderboard", height=32,
                      fg_color=("gray70", "gray30"), command=self.start_automl).grid(
            row=3, column=0, sticky="ew", pady=2)

    # ---------------------------------------------------------------- right
    def _build_right(self) -> None:
        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=2)
        right.grid_rowconfigure(3, weight=1)

        status_card = Card(right, "Progress")
        status_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        body = status_card.body
        body.grid_columnconfigure(0, weight=1)

        self._status_label = ctk.CTkLabel(body, text="Ready.", anchor="w",
                                          font=ctk.CTkFont(size=12, weight="bold"))
        self._status_label.grid(row=0, column=0, sticky="w")
        self._progress = ctk.CTkProgressBar(body)
        self._progress.set(0)
        self._progress.grid(row=1, column=0, sticky="ew", pady=(6, 4))
        self._elapsed_label = ctk.CTkLabel(body, text="", anchor="w", font=ctk.CTkFont(size=10),
                                           text_color=("gray45", "gray60"))
        self._elapsed_label.grid(row=2, column=0, sticky="w")

        badges = ctk.CTkFrame(right, fg_color="transparent")
        badges.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self._badges = {}
        for index, key in enumerate(("Models trained", "Best metric", "Last fit time", "Model size")):
            badge = StatBadge(badges, key)
            badge.grid(row=0, column=index, padx=(0, 8), sticky="ew")
            badges.grid_columnconfigure(index, weight=1)
            self._badges[key] = badge

        curve_card = Card(right, "Live training curve",
                          "Neural networks stream their loss here; other models show a summary.")
        curve_card.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        curve_card.body.grid_rowconfigure(0, weight=1)
        self._curve = PlotFrame(curve_card.body, toolbar=False,
                                placeholder="Training curves appear here during a run.")
        self._curve.grid(row=0, column=0, sticky="nsew")

        log_card = Card(right, "Training log")
        log_card.grid(row=3, column=0, sticky="nsew")
        log_card.body.grid_rowconfigure(0, weight=1)
        self._log = LogPane(log_card.body, height=140)
        self._log.grid(row=0, column=0, sticky="nsew")

    # ---------------------------------------------------------------- events
    def on_show(self) -> None:
        split = self.state.split
        self._split_slider.set(split.test_size)
        _set_switch(self._stratify, split.stratify)
        _set_switch(self._time_based, split.time_based)
        _set_switch(self._shuffle, split.shuffle)
        _set_switch(self._use_cv, split.use_cv)
        self._folds.set(split.cv_folds)
        self._cv_method.set(splitting.CV_METHODS.get(split.cv_method, "K-Fold"))
        self._on_split_change(split.test_size, silent=True)
        self._on_folds_change(split.cv_folds, silent=True)
        self._update_badges()

        if self.state.selected_model:
            spec = registry.get(self.state.selected_model)
            strategy = self.state.tuning.get("strategy", "none")
            extra = "" if strategy == "none" else f"  |  {strategy} search"
            self.set_subtitle(f"Ready to train: {spec.label}{extra}")

    def _on_split_change(self, value: float, *, silent: bool = False) -> None:
        self.state.split.test_size = round(float(value), 2)
        rows = self.state.dataset.n_rows if self.state.dataset else 0
        train = int(rows * (1 - self.state.split.test_size))
        self._split_caption.configure(
            text=f"Test size: {self.state.split.test_size:.0%}"
                 + (f"   ({train:,} train / {rows - train:,} test)" if rows else "")
        )

    def _on_folds_change(self, value: float, *, silent: bool = False) -> None:
        self.state.split.cv_folds = int(round(float(value)))
        self._folds_caption.configure(text=f"Folds: {self.state.split.cv_folds}")

    def _on_cv_method(self, label: str) -> None:
        for key, text in splitting.CV_METHODS.items():
            if text == label:
                self.state.split.cv_method = key
                break

    def _on_toggle(self) -> None:
        split = self.state.split
        split.stratify = bool(self._stratify.get())
        split.time_based = bool(self._time_based.get())
        split.shuffle = bool(self._shuffle.get())
        split.use_cv = bool(self._use_cv.get())
        if split.time_based and split.shuffle:
            _set_switch(self._shuffle, False)
            split.shuffle = False
            self._log.write("Shuffling disabled - a chronological split must keep row order.", level="warn")

    # -------------------------------------------------------------- training
    def start_training(self) -> None:
        if self._job is not None and self._job.running:
            messagebox.showinfo("Already training", "Wait for the current run to finish, or interrupt it.")
            return
        if not self.require_target():
            return
        if not self.state.selected_model:
            messagebox.showinfo("No model selected",
                                "Choose a model on the Model Selection page first.")
            return

        from training.trainer import TrainingJob, build_request

        try:
            request = build_request(
                self.state,
                run_name=self._run_name.get().strip(),
                compute_learning_curve=bool(self._learning_curve.get()),
            )
            request.params = dict(self.state.model_params)
        except Exception as exc:
            self.show_error("Cannot start training", exc)
            return

        self._begin(TrainingJob(request), f"Training {registry.get(request.model_key).label}")

    def start_batch(self) -> None:
        if not self.require_target():
            return
        keys = [m.key for m in registry.models_for_task(self.state.task, include_unavailable=False)
                if m.family != "Deep Learning"]
        if not keys:
            messagebox.showinfo("No models", f"No models are available for {self.state.task}.")
            return
        if not messagebox.askyesno(
            "Batch training",
            f"Train all {len(keys)} available {self.state.task} models one after another?\n\n"
            "This can take a while. You can interrupt at any point.",
        ):
            return

        from training.trainer import BatchTrainingJob, build_request

        requests = []
        for key in keys:
            request = build_request(self.state, model_key=key)
            request.run_name = registry.get(key).label
            request.compute_learning_curve = False
            requests.append(request)
        self._begin(BatchTrainingJob(requests), f"Batch training {len(keys)} models")

    def start_automl(self) -> None:
        if not self.require_target():
            return
        dialog = _AutoMLDialog(self)
        self.wait_window(dialog)
        if dialog.result is None:
            return
        count, tune = dialog.result

        from training.automl import AutoMLJob

        try:
            job = AutoMLJob(self.state, max_models=count, tune=tune, n_iter=8)
        except Exception as exc:
            self.show_error("Cannot start AutoML", exc)
            return
        self._begin(job, f"AutoML: {len(job.model_keys)} candidate models")

    def _begin(self, job: Any, headline: str) -> None:
        self._job = job
        self._started_at = time.time()
        self._log.clear()
        self._log.write(headline)
        self._log.write(
            f"Split: {splitting.describe_split(self.state.split, self.state.dataset.n_rows, self.state.task)}"
        )
        self._curve.show_message("Waiting for the first epoch...")
        self._progress.set(0)
        self._status_label.configure(text=headline)
        self._train_button.configure(state="disabled", text="Training...")
        self._stop_button.configure(state="normal")

        self._experiment_id = None
        if self._save_to_db.get() and self.state.dataset is not None:
            try:
                from persistence.db import get_database

                self._experiment_id = get_database().create_experiment(
                    name=headline,
                    task=self.state.task,
                    dataset_name=self.state.dataset.name,
                    dataset_path=self.state.dataset.source_path,
                    n_rows=self.state.dataset.n_rows,
                    n_features=len(self.state.dataset.feature_columns()),
                    target_column=self.state.dataset.target,
                    scenario=self.state.scenario,
                    seed=self.state.settings.random_seed,
                    preprocessing=self.state.preprocessing,
                )
            except Exception as exc:
                self._log.write(f"Could not open an experiment record: {exc}", level="warn")

        job.start()
        self.after(POLL_MS, self._poll)

    def stop_training(self) -> None:
        if self._job is not None and self._job.running:
            self._job.cancel()
            self._log.write("Interrupt requested - finishing the current step.", level="warn")
            self._stop_button.configure(state="disabled", text="Stopping...")

    # ------------------------------------------------------------- the poll
    def _poll(self) -> None:
        """Drain the worker's event queue on the UI thread."""
        job = self._job
        if job is None:
            return

        for event in job.drain():
            if event.kind == "status":
                self._status_label.configure(text=event.message)
                if event.fraction is not None:
                    self._progress.set(event.fraction)
            elif event.kind == "log":
                self._log.write(event.message)
            elif event.kind == "epoch":
                self._status_label.configure(text=event.message)
                if event.fraction is not None:
                    self._progress.set(event.fraction)
                history = event.payload.get("history")
                if history:
                    self._curve.show(lambda h=dict(history): plots.training_curve(h))
            elif event.kind == "model_done":
                run = event.payload.get("run")
                if run is not None:
                    self._record(run)
                if event.fraction is not None:
                    self._progress.set(event.fraction)
            elif event.kind == "finished":
                self._finish(event)
                return
            elif event.kind == "failed":
                self._fail(event.message)
                return

        elapsed = time.time() - self._started_at
        self._elapsed_label.configure(text=f"Elapsed {elapsed:.1f}s")

        if job.running:
            self.after(POLL_MS, self._poll)
        else:
            # The thread ended without a terminal event; drain once more then stop.
            self.after(POLL_MS, self._poll_final)

    def _poll_final(self) -> None:
        job = self._job
        if job is None:
            return
        for event in job.drain():
            if event.kind == "finished":
                self._finish(event)
                return
            if event.kind == "failed":
                self._fail(event.message)
                return
        self._reset_buttons()

    def _finish(self, event: Any) -> None:
        runs = event.payload.get("runs")
        if runs:
            for run in runs:
                if self.state.get_run(run.run_id) is None:
                    self._record(run)
        else:
            run = event.payload.get("run")
            if run is not None and self.state.get_run(run.run_id) is None:
                self._record(run)

        self._progress.set(1.0)
        elapsed = time.time() - self._started_at
        self._status_label.configure(text=f"Done - {event.message}")
        self._log.write(f"{event.message} (total {elapsed:.1f}s)", level="ok")
        self._reset_buttons()
        self._update_badges()

        best = self.state.best_run()
        if best is not None and best.history:
            self._curve.show(lambda h=dict(best.history): plots.training_curve(h))
        elif best is not None:
            self._curve.show_message(
                f"{best.model_label} does not train in epochs, so there is no live curve.\n"
                "See the Evaluate page for its learning curve and metrics."
            )

        self.status(f"Training finished: {event.message}")
        self.bus.publish(RUN_FINISHED, run=self.state.best_run())

    def _fail(self, message: str) -> None:
        self._progress.set(0)
        self._status_label.configure(text="Training failed")
        for line in message.splitlines():
            self._log.write(line, level="error")
        self._reset_buttons()
        messagebox.showerror("Training failed", message)
        self.status("Training failed")

    def _record(self, run: Any) -> None:
        self.state.add_run(run)
        key, value = run.primary_metric()
        from evaluation.metrics import format_metric

        self._log.write(f"{run.model_label}: {key} = {format_metric(key, value)} "
                        f"({run.fit_seconds:.2f}s)", level="ok")
        if self._experiment_id is not None:
            try:
                from persistence.db import get_database

                get_database().add_run(
                    self._experiment_id, run,
                    n_rows=self.state.dataset.n_rows if self.state.dataset else 0,
                )
            except Exception as exc:
                self._log.write(f"Could not save the run to history: {exc}", level="warn")
        self._update_badges()

    def _reset_buttons(self) -> None:
        self._train_button.configure(state="normal", text="Start training")
        self._stop_button.configure(state="disabled", text="Interrupt")
        self._job = None

    def _update_badges(self) -> None:
        from evaluation.metrics import format_metric
        from utils.config import human_size

        self._badges["Models trained"].set(str(len(self.state.runs)))
        best = self.state.best_run()
        if best is not None:
            key, value = best.primary_metric()
            self._badges["Best metric"].set(f"{format_metric(key, value)}")
            latest = self.state.runs[-1]
            self._badges["Last fit time"].set(f"{latest.fit_seconds:.2f}s")
            self._badges["Model size"].set(human_size(latest.model_bytes))
        else:
            for key in ("Best metric", "Last fit time", "Model size"):
                self._badges[key].set("-")
        self.bus.publish(RUNS_CHANGED, runs=self.state.runs)

    def refresh_theme(self) -> None:
        self._curve.refresh()


def _set_switch(switch: ctk.CTkSwitch, value: bool) -> None:
    if value:
        switch.select()
    else:
        switch.deselect()


class _AutoMLDialog(ctk.CTkToplevel):
    """Ask how many models AutoML should try, and whether to tune each."""

    def __init__(self, master: Any) -> None:
        super().__init__(master)
        self.title("AutoML")
        self.geometry("400x280")
        self.transient(master.winfo_toplevel())
        self.grab_set()
        self.result: tuple[int, bool] | None = None

        ctk.CTkLabel(self, text="Automated model search",
                     font=ctk.CTkFont(size=15, weight="bold")).pack(pady=(14, 4))
        ctk.CTkLabel(
            self,
            text="A short-list is chosen from your data's shape and balance, trained in order, "
                 "then ranked on the Compare page.",
            wraplength=350, justify="center", font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray60"),
        ).pack(pady=(0, 12))

        self._caption = ctk.CTkLabel(self, text="Models to try: 5", font=ctk.CTkFont(size=11, weight="bold"))
        self._caption.pack()
        self._count = ctk.CTkSlider(self, from_=2, to=10, number_of_steps=8, width=280,
                                    command=lambda v: self._caption.configure(
                                        text=f"Models to try: {int(round(float(v)))}"))
        self._count.set(5)
        self._count.pack(pady=(2, 12))

        self._tune = ctk.CTkSwitch(self, text="Also run a small random search per model (slower)")
        self._tune.pack(pady=4)

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(pady=14)
        ctk.CTkButton(buttons, text="Run AutoML", width=110, command=self._accept).pack(side="left", padx=5)
        ctk.CTkButton(buttons, text="Cancel", width=100, fg_color=("gray70", "gray30"),
                      command=self.destroy).pack(side="left", padx=5)

    def _accept(self) -> None:
        self.result = (int(round(self._count.get())), bool(self._tune.get()))
        self.destroy()
