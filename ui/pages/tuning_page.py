"""Hyperparameter tuning page: define the search space and strategy."""

from __future__ import annotations

from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from models import registry
from preprocessing.splitting import SCORING_OPTIONS, default_scoring
from training import tuning as tuning_module
from ui.pages.base import Page
from ui.widgets import Card, DataTable, info_banner, option_menu
from utils import optional
from utils.events import MODEL_SELECTED

STRATEGY_LABELS = {
    "none": "No search - use the values I set",
    "grid": "Grid search - try every combination",
    "random": "Random search - sample N combinations",
    "bayes": "Bayesian optimisation - learn where to look",
}


class TuningPage(Page):
    title = "Hyperparameter Tuning"
    subtitle = ("Search runs with cross-validation inside the training split, so the test set stays "
                "untouched until final scoring.")

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=3)
        self.content.grid_rowconfigure(0, weight=1)

        left = ctk.CTkScrollableFrame(self.content, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.grid_columnconfigure(0, weight=1)

        strategy_card = Card(left, "Search strategy")
        strategy_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        body = strategy_card.body

        self._strategy = option_menu(
            body, list(STRATEGY_LABELS.values()),
            initial=STRATEGY_LABELS[self.state.tuning.get("strategy", "none")],
            command=self._on_strategy, width=330,
        )
        self._strategy.grid(row=0, column=0, sticky="ew", pady=4)

        self._strategy_note = ctk.CTkLabel(
            body, text="", anchor="w", justify="left", wraplength=340,
            font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"),
        )
        self._strategy_note.grid(row=1, column=0, sticky="w", pady=(2, 6))

        ctk.CTkLabel(body, text="Iterations (random / Bayesian)", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=2, column=0, sticky="w")
        self._iterations_caption = ctk.CTkLabel(body, text="", anchor="w", font=ctk.CTkFont(size=10))
        self._iterations_caption.grid(row=3, column=0, sticky="w")
        self._iterations = ctk.CTkSlider(body, from_=5, to=100, number_of_steps=95,
                                         command=self._on_iterations)
        self._iterations.set(float(self.state.tuning.get("n_iter", 20)))
        self._iterations.grid(row=4, column=0, sticky="ew", pady=(2, 8))

        ctk.CTkLabel(body, text="Optimise for", anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(row=5, column=0, sticky="w")
        self._scoring = option_menu(body, ["auto"], initial="auto",
                                    command=self._on_scoring, width=330)
        self._scoring.grid(row=6, column=0, sticky="ew", pady=(2, 4))

        self._warmstart_button = ctk.CTkButton(
            body, text="Suggest from past experiments", height=30,
            fg_color=("gray70", "gray30"), command=self.apply_warmstart,
        )
        self._warmstart_button.grid(row=7, column=0, sticky="ew", pady=(8, 0))

        space_card = Card(left, "Search space",
                          "Tick a parameter to include it, and edit the values to try.")
        space_card.grid(row=1, column=0, sticky="ew")
        self._space_holder = ctk.CTkFrame(space_card.body, fg_color="transparent")
        self._space_holder.grid(row=0, column=0, sticky="ew")
        self._space_holder.grid_columnconfigure(0, weight=1)

        buttons = ctk.CTkFrame(space_card.body, fg_color="transparent")
        buttons.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkButton(buttons, text="Reset space", width=110, fg_color=("gray70", "gray30"),
                      command=self.reset_space).pack(side="left")
        ctk.CTkButton(buttons, text="Preview grid", width=110,
                      command=self.preview_grid).pack(side="left", padx=6)

        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        self._summary_card = Card(right, "Search summary")
        self._summary_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._summary = ctk.CTkTextbox(self._summary_card.body, height=150, wrap="word",
                                       font=ctk.CTkFont(size=11))
        self._summary.grid(row=0, column=0, sticky="ew")
        self._summary.configure(state="disabled")

        results = Card(right, "Last search results", "Top candidates by cross-validated score.")
        results.grid(row=1, column=0, sticky="nsew")
        results.body.grid_rowconfigure(0, weight=1)
        self._results_table = DataTable(results.body, height=12)
        self._results_table.grid(row=0, column=0, sticky="nsew")

        ctk.CTkButton(right, text="Train with this search >", height=34,
                      command=lambda: self.navigate("train")).grid(row=2, column=0, sticky="e", pady=(8, 0))

        self._entries: dict[str, dict[str, Any]] = {}
        self.bus.subscribe(MODEL_SELECTED, lambda **_: self.on_show())

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        options = ["auto"] + SCORING_OPTIONS.get(self.state.task, [])
        self._scoring.configure(values=options)
        current = self.state.tuning.get("scoring", "auto")
        self._scoring.set(current if current in options else "auto")

        self._strategy.set(STRATEGY_LABELS.get(self.state.tuning.get("strategy", "none"),
                                               STRATEGY_LABELS["none"]))
        self._on_iterations(self._iterations.get(), silent=True)
        self._update_strategy_note()
        self._build_space()
        self._render_summary()
        self._render_results()

    def _build_space(self) -> None:
        for child in self._space_holder.winfo_children():
            child.destroy()
        self._entries.clear()

        key = self.state.selected_model
        if not key:
            ctk.CTkLabel(self._space_holder, text="Select a model first.",
                         text_color=("gray45", "gray60")).grid(row=0, column=0, pady=16)
            return

        spec = registry.get(key)
        stored = self.state.tuning.get("space") or tuning_module.default_space(spec)

        for row, param in enumerate(spec.tunable_params()):
            container = ctk.CTkFrame(self._space_holder, fg_color=("gray92", "gray17"), corner_radius=6)
            container.grid(row=row, column=0, sticky="ew", pady=3)
            container.grid_columnconfigure(0, weight=1)

            check = ctk.CTkCheckBox(
                container, text=param.label, font=ctk.CTkFont(size=11, weight="bold"),
                command=self._render_summary,
            )
            check.grid(row=0, column=0, sticky="w", padx=8, pady=(6, 2))
            if param.name in stored:
                check.select()

            entry = ctk.CTkEntry(container, placeholder_text="comma separated values")
            values = stored.get(param.name, param.grid_values())
            entry.insert(0, ", ".join(str(v) for v in values))
            entry.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
            entry.bind("<FocusOut>", lambda _e: self._render_summary())
            entry.bind("<Return>", lambda _e: self._render_summary())

            self._entries[param.name] = {"check": check, "entry": entry, "param": param}

        if not self._entries:
            ctk.CTkLabel(self._space_holder, text=f"{spec.label} has no tunable parameters.",
                         text_color=("gray45", "gray60")).grid(row=0, column=0, pady=16)

    def collect_space(self) -> dict[str, list[Any]]:
        """Read the ticked parameters and parse their value lists."""
        space: dict[str, list[Any]] = {}
        for name, widgets in self._entries.items():
            if not widgets["check"].get():
                continue
            param = widgets["param"]
            values = _parse_values(widgets["entry"].get(), param)
            if values:
                space[name] = values
        self.state.tuning["space"] = space
        return space

    # ---------------------------------------------------------------- events
    def _on_strategy(self, label: str) -> None:
        for key, text in STRATEGY_LABELS.items():
            if text == label:
                if key == "bayes" and not optional.has("skopt"):
                    messagebox.showwarning(
                        "Bayesian optimisation unavailable", optional.missing_reason("skopt"))
                    self._strategy.set(STRATEGY_LABELS[self.state.tuning.get("strategy", "none")])
                    return
                self.state.tuning["strategy"] = key
                break
        self._update_strategy_note()
        self._render_summary()

    def _update_strategy_note(self) -> None:
        notes = {
            "none": "The model trains once with the values from the Model page.",
            "grid": "Exhaustive: cost is the product of every value list. Kept under 200 combinations.",
            "random": "Samples uniformly from the space. Usually finds a good result far sooner than a grid.",
            "bayes": "Fits a Gaussian-process surrogate and samples where improvement looks likely. "
                     "Best when each fit is expensive.",
        }
        self._strategy_note.configure(text=notes.get(self.state.tuning.get("strategy", "none"), ""))

    def _on_iterations(self, value: float, *, silent: bool = False) -> None:
        count = int(round(float(value)))
        self.state.tuning["n_iter"] = count
        self._iterations_caption.configure(text=f"{count} candidate fits")
        if not silent:
            self._render_summary()

    def _on_scoring(self, value: str) -> None:
        self.state.tuning["scoring"] = value
        self._render_summary()

    # --------------------------------------------------------------- summary
    def _render_summary(self) -> None:
        space = self.collect_space()
        strategy = self.state.tuning.get("strategy", "none")
        scoring = self.state.tuning.get("scoring", "auto")
        if scoring == "auto":
            scoring = f"auto ({default_scoring(self.state.task)})"

        lines = [f"Strategy: {STRATEGY_LABELS[strategy]}", f"Optimising: {scoring}", ""]

        if strategy == "none":
            lines.append("No search will run. The model trains once with your chosen values.")
        elif not space:
            lines.append("No parameters ticked - the search has nothing to explore.")
            lines.append("Tick at least one parameter on the left.")
        else:
            total = tuning_module.grid_size(space)
            lines.append(f"Parameters in the space: {len(space)}")
            lines += [f"  - {line}" for line in tuning_module.describe_space(space)]
            lines.append("")
            if strategy == "grid":
                lines.append(f"Combinations: {total:,}")
                if total > 200:
                    lines.append("WARNING: above the 200-combination limit; trim the lists or use "
                                 "random search.")
            else:
                iterations = int(self.state.tuning.get("n_iter", 20))
                lines.append(f"Candidate fits: {min(iterations, total):,} of {total:,} possible")

            folds = max(2, min(int(self.state.split.cv_folds), 5))
            fits = (total if strategy == "grid" else min(int(self.state.tuning.get("n_iter", 20)), total)) * folds
            lines.append(f"Total model fits (with {folds}-fold CV): {fits:,}")

        self._summary.configure(state="normal")
        self._summary.delete("1.0", "end")
        self._summary.insert("end", "\n".join(lines))
        self._summary.configure(state="disabled")

    def _render_results(self) -> None:
        run = next((r for r in reversed(self.state.runs) if r.tuning_summary), None)
        if run is None or not run.tuning_summary:
            self._results_table.clear()
            return

        rows = []
        for entry in run.tuning_summary.get("top_results", []):
            row = {"Rank": entry["rank"], "CV score": f"{entry['score']:.4f}",
                   "Std": f"{entry['std']:.4f}"}
            row.update({k: str(v) for k, v in entry["params"].items()})
            rows.append(row)
        if rows:
            self._results_table.set_rows(rows)

    # --------------------------------------------------------------- actions
    def preview_grid(self) -> None:
        space = self.collect_space()
        if not space:
            messagebox.showinfo("Nothing to preview", "Tick at least one parameter first.")
            return
        combinations = tuning_module.expand_grid(space)
        self._results_table.set_rows(
            [{"#": i + 1, **{k: str(v) for k, v in combo.items()}}
             for i, combo in enumerate(combinations[:200])]
        )
        self.status(f"Grid preview: {len(combinations):,} combinations"
                    + (" (showing first 200)" if len(combinations) > 200 else ""))

    def reset_space(self) -> None:
        if not self.state.selected_model:
            return
        self.state.tuning["space"] = {}
        self._build_space()
        self._render_summary()

    def apply_warmstart(self) -> None:
        if not self.state.selected_model:
            messagebox.showinfo("No model selected", "Choose a model first.")
            return
        if self.state.dataset is None:
            messagebox.showinfo("No data", "Load a dataset first.")
            return

        from persistence.db import get_database

        history = get_database().warmstart_history(self.state.task)
        suggestion = tuning_module.warmstart_suggestion(
            self.state.selected_model,
            self.state.dataset.n_rows,
            len(self.state.dataset.feature_columns()),
            history,
        )
        if suggestion is None:
            messagebox.showinfo(
                "No similar experiment found",
                "Nothing in the experiment history matches this model and data shape yet.\n\n"
                "Train a few models and the suggestion will improve.",
            )
            return

        self.state.model_params.update(suggestion["params"])
        messagebox.showinfo(
            "Warm start applied",
            f"Copied hyperparameters from '{suggestion['source']}'\n"
            f"(trained on {suggestion['similarity']}, scored {suggestion['metric']:.4f}).\n\n"
            "They are now set on the Model page.",
        )
        self.status("Applied warm-start hyperparameters from a previous experiment")

    def refresh_theme(self) -> None:
        self._results_table.refresh_theme()


def _parse_values(text: str, param: Any) -> list[Any]:
    """Parse a comma-separated list into the parameter's declared type."""
    values: list[Any] = []
    for raw in str(text).split(","):
        token = raw.strip()
        if not token:
            continue
        if param.kind == "choice":
            match = next((c for c in param.choices if str(c) == token), None)
            values.append(match if match is not None else token)
        elif param.kind == "bool":
            values.append(token.lower() in {"1", "true", "yes", "on"})
        else:
            try:
                values.append(int(token) if param.kind == "int" else float(token))
            except ValueError:
                continue
    # De-duplicate while preserving order.
    seen: list[Any] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen
