"""Model selection page: browse the catalogue by task and family."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk

from models import registry
from ui.pages.base import Page
from ui.widgets import Card, ParamForm, bullet_list, info_banner
from utils import optional
from utils.events import DATASET_LOADED, MODEL_SELECTED, TARGET_CHANGED

TAB_TASKS = {
    "Regression": "regression",
    "Classification": "classification",
    "Clustering": "clustering",
    "Deep Learning": "deep",
    "Dim. Reduction": "dimensionality",
}

SPEED_MARK = {"fast": "fast", "medium": "medium", "slow": "slow"}


class ModelPage(Page):
    title = "Model Selection"
    subtitle = "Pick an algorithm. Models needing an uninstalled library are shown but disabled."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=3)
        self.content.grid_rowconfigure(0, weight=1)

        self._tabs = ctk.CTkTabview(self.content)
        self._tabs.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._lists: dict[str, ctk.CTkScrollableFrame] = {}
        for name in TAB_TASKS:
            self._tabs.add(name)
            self._tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._tabs.tab(name).grid_rowconfigure(0, weight=1)
            holder = ctk.CTkScrollableFrame(self._tabs.tab(name), fg_color="transparent")
            holder.grid(row=0, column=0, sticky="nsew")
            holder.grid_columnconfigure(0, weight=1)
            self._lists[name] = holder
        self._tabs.configure(command=self._on_tab_change)

        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        self._details = Card(right, "Selected model", "Nothing selected yet.")
        self._details.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._details_body = ctk.CTkFrame(self._details.body, fg_color="transparent")
        self._details_body.grid(row=0, column=0, sticky="ew")
        self._details_body.grid_columnconfigure(0, weight=1)

        params = Card(right, "Hyperparameters", "Tune by hand, or search automatically on the next page.")
        params.grid(row=1, column=0, sticky="nsew")
        params.body.grid_rowconfigure(0, weight=1)
        self._form = ParamForm(params.body, on_change=self._on_params_changed, fg_color="transparent")
        self._form.grid(row=0, column=0, sticky="nsew")

        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkButton(actions, text="Configure search >", width=160,
                      command=lambda: self.navigate("tuning")).pack(side="left")
        ctk.CTkButton(actions, text="Train this model >", width=160,
                      command=lambda: self.navigate("train")).pack(side="left", padx=6)

        self._buttons: dict[str, ctk.CTkButton] = {}
        self.bus.subscribe(DATASET_LOADED, lambda **_: self.on_show())
        self.bus.subscribe(TARGET_CHANGED, lambda **_: self.on_show())

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        preferred = {
            "classification": "Classification",
            "regression": "Regression",
            "clustering": "Clustering",
        }.get(self.state.task)
        if preferred and self._tabs.get() not in TAB_TASKS:
            self._tabs.set(preferred)
        elif preferred and self._current_task() != self.state.task and self._tabs.get() != "Deep Learning":
            self._tabs.set(preferred)

        for name in TAB_TASKS:
            self._populate(name)
        self._render_details()

    def _current_task(self) -> str:
        return TAB_TASKS.get(self._tabs.get(), "classification")

    def _on_tab_change(self) -> None:
        task = self._current_task()
        if task in {"classification", "regression", "clustering"} and task != self.state.task:
            self.state.task = task
            self.status(f"Task switched to {task}")
        self._populate(self._tabs.get())

    def _populate(self, tab_name: str) -> None:
        holder = self._lists[tab_name]
        for child in holder.winfo_children():
            child.destroy()

        task_key = TAB_TASKS[tab_name]
        if task_key == "deep":
            from models.deep import backend_name, deep_models

            models = deep_models(self.state.task if self.state.task in {"classification", "regression"}
                                 else "classification")
            banner = info_banner(
                holder,
                f"Backend in use: {backend_name()}."
                + ("" if optional.has("tensorflow") else
                   "\nInstall TensorFlow for real CNN, LSTM, GRU and autoencoder architectures. "
                   "Dense networks still train via scikit-learn's MLP."),
                kind="ok" if optional.has("tensorflow") else "warn", wraplength=380,
            )
            banner.grid(row=0, column=0, sticky="ew", pady=(0, 8), ipady=6, ipadx=8)
            start_row = 1
            grouped = {"Deep Learning": models}
        else:
            grouped = registry.families(task_key)
            start_row = 0

        row = start_row
        if not grouped:
            ctk.CTkLabel(holder, text="No models registered for this task.",
                         text_color=("gray45", "gray60")).grid(row=row, column=0, pady=20)
            return

        recommended = set()
        if self.state.dataset is not None and task_key in {"classification", "regression", "clustering"}:
            recommended = set(registry.recommended_models(
                task_key, self.state.dataset.n_rows,
                len(self.state.dataset.feature_columns()), limit=3,
            ))

        for family, models in sorted(grouped.items()):
            ctk.CTkLabel(
                holder, text=family.upper(), anchor="w",
                font=ctk.CTkFont(size=10, weight="bold"), text_color=("gray40", "gray60"),
            ).grid(row=row, column=0, sticky="w", pady=(8, 2), padx=4)
            row += 1

            for spec in models:
                row = self._add_model_button(holder, spec, row, spec.key in recommended)

    def _add_model_button(self, holder: Any, spec: registry.ModelSpec, row: int, recommended: bool) -> int:
        available = spec.available
        selected = self.state.selected_model == spec.key

        label = spec.label
        if recommended and available:
            label = f"{label}   [recommended]"

        button = ctk.CTkButton(
            holder,
            text=label,
            anchor="w",
            height=32,
            font=ctk.CTkFont(size=12, weight="bold" if selected else "normal"),
            fg_color=("#3B8ED0", "#1F6AA5") if selected else ("gray88", "gray22"),
            text_color=("white", "white") if selected else (
                ("gray10", "gray90") if available else ("gray55", "gray45")),
            hover_color=("#36719F", "#144870") if available else ("gray88", "gray22"),
            state="normal" if available else "disabled",
            command=lambda k=spec.key: self.select_model(k),
        )
        button.grid(row=row, column=0, sticky="ew", padx=4, pady=2)
        self._buttons[spec.key] = button
        row += 1

        caption = spec.unavailable_reason if not available else f"{SPEED_MARK[spec.speed]}  |  {spec.description}"
        ctk.CTkLabel(
            holder, text=caption, anchor="w", justify="left", wraplength=360,
            font=ctk.CTkFont(size=10),
            text_color=("#B5651D", "#E0A458") if not available else ("gray45", "gray58"),
        ).grid(row=row, column=0, sticky="w", padx=12, pady=(0, 4))
        return row + 1

    # -------------------------------------------------------------- selection
    def select_model(self, key: str) -> None:
        spec = registry.get(key)
        if not spec.available:
            self.show_error("Model unavailable", spec.unavailable_reason)
            return

        self.state.selected_model = key
        self.state.model_params = spec.defaults()
        self.state.tuning["space"] = {}
        self._form.load(spec, self.state.model_params)
        self._render_details()
        self._populate(self._tabs.get())
        self.bus.publish(MODEL_SELECTED, model_key=key)
        self.status(f"Selected {spec.label}")

    def _on_params_changed(self, values: dict[str, Any]) -> None:
        self.state.model_params = values
        self.state.dirty = True

    def _render_details(self) -> None:
        for child in self._details_body.winfo_children():
            child.destroy()

        key = self.state.selected_model
        if not key:
            self._details.configure()
            ctk.CTkLabel(
                self._details_body,
                text="Choose a model from the list on the left.",
                text_color=("gray45", "gray60"), font=ctk.CTkFont(size=12),
            ).grid(row=0, column=0, sticky="w")
            return

        spec = registry.get(key)
        facts = [
            f"Family: {spec.family}",
            f"Task: {spec.task}",
            f"Training speed: {spec.speed}",
            f"Probability estimates: {'yes' if spec.supports_proba else 'no'}",
            f"Feature importance: {'yes' if spec.supports_importance else 'via permutation/SHAP'}",
            f"Early stopping: {'yes' if spec.supports_early_stopping else 'no'}",
        ]
        if spec.handles_categorical:
            facts.append("Handles categorical features natively")
        bullet_list(self._details_body, facts).grid(row=0, column=0, sticky="w")

        if self.state.dataset is None:
            info_banner(self._details_body, "Load a dataset before training.", kind="warn").grid(
                row=1, column=0, sticky="ew", pady=(8, 0), ipady=6, ipadx=8)
        elif spec.task != self.state.task and spec.task in {"classification", "regression", "clustering"}:
            info_banner(
                self._details_body,
                f"This model is for {spec.task}, but the current task is {self.state.task}. "
                "Change the task on the Data page, or pick a different model.",
                kind="warn",
            ).grid(row=1, column=0, sticky="ew", pady=(8, 0), ipady=6, ipadx=8)

    def refresh_theme(self) -> None:
        self._populate(self._tabs.get())
