"""Sidebar navigation, top toolbar and status bar."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

NAV_ITEMS = [
    ("data", "Data", "Upload and preview"),
    ("preprocess", "Preprocessing", "Build the pipeline"),
    ("models", "Model Selection", "Choose an algorithm"),
    ("tuning", "Hyperparameters", "Set or search values"),
    ("train", "Train", "Fit and watch progress"),
    ("evaluate", "Evaluate", "Metrics and charts"),
    ("compare", "Compare", "Leaderboard and ensembles"),
    ("predict", "Predict", "Score new data"),
    ("export", "Export & History", "Save and report"),
    ("scenarios", "Scenarios", "Guided examples"),
]


class Sidebar(ctk.CTkFrame):
    """Left-hand navigation rail."""

    def __init__(self, master: Any, on_navigate: Callable[[str], None], **kwargs: Any) -> None:
        kwargs.setdefault("corner_radius", 0)
        kwargs.setdefault("width", 218)
        super().__init__(master, **kwargs)
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)

        self.on_navigate = on_navigate
        self._buttons: dict[str, ctk.CTkButton] = {}
        self._active: str | None = None

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(16, 10))
        ctk.CTkLabel(header, text="AI/ML", anchor="w",
                     font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(header, text="Training Studio", anchor="w",
                     font=ctk.CTkFont(size=13), text_color=("gray35", "gray65")).grid(
            row=1, column=0, sticky="w")

        for index, (key, label, hint) in enumerate(NAV_ITEMS, start=1):
            button = ctk.CTkButton(
                self, text=f"{index if index <= 9 else ' '}   {label}", anchor="w", height=38,
                corner_radius=6, fg_color="transparent",
                hover_color=("gray82", "gray26"), text_color=("gray15", "gray88"),
                font=ctk.CTkFont(size=13),
                command=lambda k=key: self.on_navigate(k),
            )
            button.grid(row=index, column=0, sticky="ew", padx=8, pady=1)
            self._buttons[key] = button

        self.grid_rowconfigure(len(NAV_ITEMS) + 1, weight=1)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=len(NAV_ITEMS) + 2, column=0, sticky="ew", padx=12, pady=10)
        footer.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(footer, text="Appearance", anchor="w", font=ctk.CTkFont(size=10),
                     text_color=("gray45", "gray60")).grid(row=0, column=0, sticky="w")
        self.theme_menu = ctk.CTkOptionMenu(footer, values=["Dark", "Light", "System"], width=180)
        self.theme_menu.grid(row=1, column=0, sticky="ew", pady=(2, 0))

    def set_active(self, key: str) -> None:
        for name, button in self._buttons.items():
            active = name == key
            button.configure(
                fg_color=("#3B8ED0", "#1F6AA5") if active else "transparent",
                text_color=("white", "white") if active else ("gray15", "gray88"),
                font=ctk.CTkFont(size=13, weight="bold" if active else "normal"),
            )
        self._active = key


class Toolbar(ctk.CTkFrame):
    """Top bar: project actions, scenario loading, settings and help."""

    def __init__(self, master: Any, actions: dict[str, Callable[[], None]], **kwargs: Any) -> None:
        kwargs.setdefault("corner_radius", 0)
        kwargs.setdefault("height", 48)
        super().__init__(master, **kwargs)
        self.grid_propagate(False)
        self.grid_columnconfigure(6, weight=1)

        def button(column: int, text: str, key: str, width: int = 110, **extra: Any) -> ctk.CTkButton:
            widget = ctk.CTkButton(
                self, text=text, width=width, height=30, font=ctk.CTkFont(size=12),
                command=actions.get(key, lambda: None), **extra,
            )
            widget.grid(row=0, column=column, padx=(8 if column == 0 else 4, 0), pady=9)
            return widget

        button(0, "New project", "new", 110, fg_color=("gray70", "gray30"),
               hover_color=("gray60", "gray40"))
        button(1, "Open...", "open", 90, fg_color=("gray70", "gray30"),
               hover_color=("gray60", "gray40"))
        button(2, "Save", "save", 80)
        button(3, "Load scenario", "scenario", 125)
        button(4, "Export model", "export", 115, fg_color=("gray70", "gray30"),
               hover_color=("gray60", "gray40"))

        self.project_label = ctk.CTkLabel(
            self, text="Untitled project", anchor="w",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.project_label.grid(row=0, column=6, sticky="w", padx=16)

        button(7, "Settings", "settings", 90, fg_color=("gray70", "gray30"),
               hover_color=("gray60", "gray40"))
        button(8, "Help", "help", 70, fg_color=("gray70", "gray30"),
               hover_color=("gray60", "gray40"))
        self.grid_columnconfigure(8, weight=0)

    def set_project(self, name: str, dirty: bool) -> None:
        self.project_label.configure(text=f"{name}{'  *' if dirty else ''}")


class StatusBar(ctk.CTkFrame):
    """Bottom bar: data shape, selected model, best metric, last action."""

    def __init__(self, master: Any, **kwargs: Any) -> None:
        kwargs.setdefault("corner_radius", 0)
        kwargs.setdefault("height", 30)
        super().__init__(master, **kwargs)
        self.grid_propagate(False)
        self.grid_columnconfigure(3, weight=1)

        font = ctk.CTkFont(size=11)
        self._data = ctk.CTkLabel(self, text="No data", anchor="w", font=font)
        self._data.grid(row=0, column=0, sticky="w", padx=(12, 0))

        self._model = ctk.CTkLabel(self, text="No model", anchor="w", font=font,
                                   text_color=("gray40", "gray62"))
        self._model.grid(row=0, column=1, sticky="w", padx=18)

        self._metric = ctk.CTkLabel(self, text="", anchor="w", font=font,
                                    text_color=("#2E7D32", "#66BB6A"))
        self._metric.grid(row=0, column=2, sticky="w", padx=(0, 18))

        self._action = ctk.CTkLabel(self, text="Ready", anchor="e", font=font,
                                    text_color=("gray40", "gray62"))
        self._action.grid(row=0, column=3, sticky="e", padx=12)

    def update_state(self, state: Any) -> None:
        import time

        if state.dataset is not None:
            target = state.dataset.target or "no target"
            self._data.configure(text=f"{state.dataset.shape_label}  |  {target}  |  {state.task}")
        else:
            self._data.configure(text="No data loaded")

        if state.selected_model:
            from models import registry

            try:
                self._model.configure(text=registry.get(state.selected_model).label)
            except KeyError:
                self._model.configure(text=state.selected_model)
        else:
            self._model.configure(text="No model selected")

        best = state.best_run()
        if best is not None:
            from evaluation.metrics import format_metric

            key, value = best.primary_metric()
            self._model.configure(text=self._model.cget("text"))
            self._metric.configure(
                text=f"best: {best.model_label} {key}={format_metric(key, value)} "
                     f"({len(state.runs)} run{'s' if len(state.runs) != 1 else ''})"
            )
        else:
            self._metric.configure(text="")

        self._action.configure(text=f"{state.last_action}   {time.strftime('%H:%M:%S')}")

    def set_action(self, message: str) -> None:
        import time

        self._action.configure(text=f"{message}   {time.strftime('%H:%M:%S')}")
