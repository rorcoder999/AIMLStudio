"""Scenario page: pick a pre-built tutorial and load it in one click."""

from __future__ import annotations

from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from scenarios.templates import SCENARIOS, Scenario, apply_scenario
from ui.pages.base import Page
from ui.widgets import Card, bullet_list, info_banner

DIFFICULTY_COLOUR = {
    "Beginner": ("#2E9E5B", "#3FB873"),
    "Intermediate": ("#D68910", "#E5A83A"),
    "Advanced": ("#C0392B", "#E06A5C"),
    "Any": ("gray45", "gray60"),
}


class ScenarioPage(Page):
    title = "Scenarios"
    subtitle = "Ready-made datasets with sensible preprocessing, suggested models and a walkthrough."

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=2)
        self.content.grid_columnconfigure(1, weight=3)
        self.content.grid_rowconfigure(0, weight=1)

        self._list = ctk.CTkScrollableFrame(self.content, label_text="Available scenarios")
        self._list.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._list.grid_columnconfigure(0, weight=1)

        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        self._detail = ctk.CTkScrollableFrame(right, fg_color="transparent")
        self._detail.grid(row=0, column=0, sticky="nsew")
        self._detail.grid_columnconfigure(0, weight=1)

        self._load_button = ctk.CTkButton(
            right, text="Load this scenario", height=40,
            font=ctk.CTkFont(size=14, weight="bold"), command=self.load_selected, state="disabled",
        )
        self._load_button.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        self._selected: Scenario | None = None
        self._buttons: dict[str, ctk.CTkButton] = {}
        self._render_list()
        self.select(SCENARIOS[0].key)

    def _render_list(self) -> None:
        for child in self._list.winfo_children():
            child.destroy()
        self._buttons.clear()

        for row, scenario in enumerate(SCENARIOS):
            selected = self._selected is not None and self._selected.key == scenario.key
            button = ctk.CTkButton(
                self._list,
                text=f"{scenario.icon}  {scenario.title}",
                anchor="w", height=38,
                font=ctk.CTkFont(size=13, weight="bold" if selected else "normal"),
                fg_color=("#3B8ED0", "#1F6AA5") if selected else ("gray88", "gray22"),
                text_color=("white", "white") if selected else ("gray10", "gray90"),
                hover_color=("#36719F", "#144870"),
                command=lambda k=scenario.key: self.select(k),
            )
            button.grid(row=row * 2, column=0, sticky="ew", padx=4, pady=(4, 0))
            self._buttons[scenario.key] = button

            ctk.CTkLabel(
                self._list, text=f"{scenario.difficulty}  |  {scenario.task}", anchor="w",
                font=ctk.CTkFont(size=10),
                text_color=DIFFICULTY_COLOUR.get(scenario.difficulty, ("gray45", "gray60")),
            ).grid(row=row * 2 + 1, column=0, sticky="w", padx=14, pady=(0, 4))

    def select(self, key: str) -> None:
        self._selected = next((s for s in SCENARIOS if s.key == key), None)
        self._render_list()
        self._render_detail()
        self._load_button.configure(state="normal" if self._selected else "disabled")

    def _render_detail(self) -> None:
        for child in self._detail.winfo_children():
            child.destroy()

        scenario = self._selected
        if scenario is None:
            return

        row = 0
        ctk.CTkLabel(self._detail, text=scenario.title, anchor="w",
                     font=ctk.CTkFont(size=18, weight="bold")).grid(
            row=row, column=0, sticky="w", pady=(0, 2))
        row += 1
        ctk.CTkLabel(self._detail, text=scenario.summary, anchor="w", justify="left", wraplength=560,
                     font=ctk.CTkFont(size=12), text_color=("gray30", "gray70")).grid(
            row=row, column=0, sticky="w", pady=(0, 10))
        row += 1

        facts = Card(self._detail, "At a glance")
        facts.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        lines = [
            f"Task: {scenario.task}",
            f"Difficulty: {scenario.difficulty}",
            f"Target column: {scenario.target or 'none (unsupervised)'}",
        ]
        if scenario.dataset_file:
            path = scenario.dataset_path
            exists = path is not None and path.exists()
            lines.append(f"Dataset file: {scenario.dataset_file}"
                         + ("" if exists else "  (will be generated on load)"))
        if scenario.drop_columns:
            lines.append(f"Columns dropped automatically: {', '.join(scenario.drop_columns)}")
        bullet_list(facts.body, lines).grid(row=0, column=0, sticky="w")
        row += 1

        if scenario.walkthrough:
            guide = Card(self._detail, "Walkthrough", "What matters in this problem, and why.")
            guide.grid(row=row, column=0, sticky="ew", pady=(0, 8))
            for index, step in enumerate(scenario.walkthrough, start=1):
                ctk.CTkLabel(
                    guide.body, text=f"{index}.  {step}", anchor="w", justify="left", wraplength=560,
                    font=ctk.CTkFont(size=11),
                ).grid(row=index, column=0, sticky="w", pady=2)
            row += 1

        if scenario.suggested_models:
            from models import registry

            models = Card(self._detail, "Suggested models")
            models.grid(row=row, column=0, sticky="ew", pady=(0, 8))
            lines = []
            for key in scenario.suggested_models:
                try:
                    spec = registry.get(key)
                except KeyError:
                    continue
                lines.append(f"{spec.label}" + ("" if spec.available
                                                else f"   (unavailable - {spec.unavailable_reason})"))
            bullet_list(models.body, lines).grid(row=0, column=0, sticky="w")
            row += 1

        if scenario.evaluation_focus:
            focus = Card(self._detail, "What to look at")
            focus.grid(row=row, column=0, sticky="ew", pady=(0, 8))
            bullet_list(focus.body, scenario.evaluation_focus).grid(row=0, column=0, sticky="w")
            row += 1

        if scenario.notes:
            info_banner(self._detail, scenario.notes, kind="warn", wraplength=560).grid(
                row=row, column=0, sticky="ew", pady=(0, 8), ipady=8, ipadx=8)
            row += 1

    def load_selected(self) -> None:
        scenario = self._selected
        if scenario is None:
            return

        if self.state.runs and not messagebox.askyesno(
            "Load scenario",
            f"Loading '{scenario.title}' replaces the current dataset and configuration.\n\n"
            f"You have {len(self.state.runs)} trained run(s) in this session - they will be cleared.\n\n"
            "Continue?",
        ):
            return

        self.status(f"Loading {scenario.title}...")
        try:
            report = apply_scenario(self.state, scenario.key)
        except Exception as exc:
            self.show_error("Could not load the scenario", exc)
            return

        self.state.runs = []
        from utils.events import DATASET_LOADED, RUNS_CHANGED

        self.bus.publish(RUNS_CHANGED, runs=self.state.runs)
        if self.state.dataset is not None:
            self.bus.publish(DATASET_LOADED, dataset=self.state.dataset)

        message = (f"Loaded {scenario.title}: {report['rows']:,} rows."
                   if report["rows"] else f"{scenario.title} ready - load your own data next.")
        for warning in report["warnings"]:
            message += f"\n\n{warning}"

        messagebox.showinfo(scenario.title, message)
        self.status(message.splitlines()[0])
        self.navigate("data" if scenario.dataset_file else "data")

    def on_show(self) -> None:
        self._render_list()
