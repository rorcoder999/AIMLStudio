"""The main application window."""

from __future__ import annotations

import traceback
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk

from evaluation import plots
from ui import dialogs
from ui.pages import (
    ComparePage,
    DataPage,
    EvaluatePage,
    ExportPage,
    ModelPage,
    PredictPage,
    PreprocessPage,
    ScenarioPage,
    TrainPage,
    TuningPage,
)
from ui.shell import NAV_ITEMS, Sidebar, StatusBar, Toolbar
from utils.config import (
    APP_NAME,
    APP_VERSION,
    PROJECT_EXTENSION,
    PROJECTS_DIR,
    Settings,
    ensure_directories,
    set_global_seed,
)
from utils.events import NAVIGATE, PROJECT_LOADED, RUNS_CHANGED, STATUS
from utils.state import AppState

PAGE_CLASSES = {
    "data": DataPage,
    "preprocess": PreprocessPage,
    "models": ModelPage,
    "tuning": TuningPage,
    "train": TrainPage,
    "evaluate": EvaluatePage,
    "compare": ComparePage,
    "predict": PredictPage,
    "export": ExportPage,
    "scenarios": ScenarioPage,
}


class StudioApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ensure_directories()
        self.settings = Settings.load()
        set_global_seed(self.settings.random_seed)

        ctk.set_appearance_mode(self.settings.theme)
        ctk.set_default_color_theme(self.settings.color_theme)
        plots.apply_theme("light" if self.settings.theme == "light" else "dark")

        self.state_model = AppState(self.settings)
        self.title(f"{APP_NAME} v{APP_VERSION}")
        self.geometry("1500x940")
        self.minsize(1150, 720)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_layout()
        self._bind_events()
        self._bind_shortcuts()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(60, self._post_start)

    # ----------------------------------------------------------------- layout
    def _build_layout(self) -> None:
        self.sidebar = Sidebar(self, self.navigate)
        self.sidebar.grid(row=0, column=0, rowspan=3, sticky="nsew")
        self.sidebar.theme_menu.configure(command=self._on_theme_change)
        self.sidebar.theme_menu.set(self.settings.theme.capitalize())

        self.toolbar = Toolbar(self, {
            "new": self.new_project,
            "open": self.open_project,
            "save": self.save_project,
            "scenario": lambda: self.navigate("scenarios"),
            "export": lambda: self.navigate("export"),
            "settings": self.open_settings,
            "help": self.open_help,
        })
        self.toolbar.grid(row=0, column=1, sticky="ew")

        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.grid(row=1, column=1, sticky="nsew")
        self.container.grid_columnconfigure(0, weight=1)
        self.container.grid_rowconfigure(0, weight=1)

        self.status_bar = StatusBar(self)
        self.status_bar.grid(row=2, column=1, sticky="ew")

        self.pages: dict[str, Any] = {}
        self._current_page: str | None = None

    def _bind_events(self) -> None:
        bus = self.state_model.bus
        bus.subscribe(NAVIGATE, lambda page, **_: self.navigate(page))
        bus.subscribe(STATUS, lambda message, **_: self._on_status(message))
        bus.subscribe(RUNS_CHANGED, lambda **_: self._refresh_status())

    def _bind_shortcuts(self) -> None:
        bindings = {
            "<Control-o>": lambda _e: self.open_project(),
            "<Control-s>": lambda _e: self.save_project(),
            "<Control-S>": lambda _e: self.save_project_as(),
            "<Control-Shift-S>": lambda _e: self.save_project_as(),
            "<Control-n>": lambda _e: self.new_project(),
            "<Control-d>": lambda _e: self._page_action("data", "load_file"),
            "<Control-l>": lambda _e: self.navigate("scenarios"),
            "<Control-t>": lambda _e: self.navigate("train"),
            "<Control-e>": lambda _e: self.navigate("evaluate"),
            "<Control-r>": lambda _e: self._page_action("train", "start_training"),
            "<Control-period>": lambda _e: self._page_action("train", "stop_training"),
            "<Control-p>": lambda _e: self._page_action("export", "export_pdf"),
            "<Control-k>": lambda _e: self.toggle_theme(),
            "<F1>": lambda _e: self.open_help(),
            "<F5>": lambda _e: self.refresh_page(),
        }
        for sequence, handler in bindings.items():
            self.bind_all(sequence, handler)

        for index, (key, _, _) in enumerate(NAV_ITEMS[:9], start=1):
            self.bind_all(f"<Alt-Key-{index}>", lambda _e, k=key: self.navigate(k))

    def _post_start(self) -> None:
        """Deferred start-up work, once the window is on screen."""
        from scenarios import datasets_builder

        try:
            datasets_builder.build_all()
        except Exception as exc:
            print(f"Could not generate the sample datasets: {exc}")

        try:
            from persistence.db import get_database

            get_database()
        except Exception as exc:
            messagebox.showwarning(
                "Experiment history unavailable",
                f"The database could not be opened, so runs will not be recorded:\n\n{exc}",
            )

        self.navigate("data")
        self.state_model.status("Studio ready - load a dataset or pick a scenario")
        self._seed_history()

    def _seed_history(self) -> None:
        """On a brand-new install, populate the history with a few real runs.

        Done on a worker thread: it trains several small models, which would
        otherwise freeze the window for a couple of seconds on first launch.
        """
        import threading

        def work() -> None:
            try:
                from persistence.seed import seed_if_empty

                result = seed_if_empty()
            except Exception as exc:
                print(f"Could not seed the experiment history: {exc}")
                return
            if result:
                self.after(0, lambda: self._on_seeded(result))

        threading.Thread(target=work, name="aiml-seed", daemon=True).start()

    def _on_seeded(self, result: dict[str, int]) -> None:
        self.state_model.status(
            f"Seeded the history with {result['runs']} example run(s) "
            f"across {result['experiments']} experiment(s)"
        )
        export_page = self.pages.get("export")
        if export_page is not None:
            try:
                export_page.on_show()
            except Exception:
                traceback.print_exc()

    # -------------------------------------------------------------- navigation
    def navigate(self, key: str) -> None:
        if key not in PAGE_CLASSES:
            return

        if key not in self.pages:
            try:
                page = PAGE_CLASSES[key](self.container, self.state_model)
                page.ensure_built()
                self.pages[key] = page
            except Exception as exc:
                traceback.print_exc()
                messagebox.showerror("Page failed to load",
                                     f"The {key} page could not be created:\n\n{exc}")
                return

        for name, page in self.pages.items():
            if name != key:
                page.grid_remove()

        page = self.pages[key]
        page.grid(row=0, column=0, sticky="nsew")
        try:
            page.on_show()
        except Exception:
            traceback.print_exc()

        self.sidebar.set_active(key)
        self._current_page = key
        self._refresh_status()

    def refresh_page(self) -> None:
        if self._current_page and self._current_page in self.pages:
            try:
                self.pages[self._current_page].on_show()
                self.state_model.status(f"Refreshed {self._current_page}")
            except Exception:
                traceback.print_exc()

    def _page_action(self, page_key: str, method: str) -> None:
        """Navigate to a page and invoke one of its actions (used by shortcuts)."""
        self.navigate(page_key)
        page = self.pages.get(page_key)
        action = getattr(page, method, None)
        if callable(action):
            action()

    # ----------------------------------------------------------------- status
    def _on_status(self, message: str) -> None:
        self.status_bar.set_action(message)
        self._refresh_status()

    def _refresh_status(self) -> None:
        self.status_bar.update_state(self.state_model)
        name = (Path(self.state_model.project_path).stem
                if self.state_model.project_path else "Untitled project")
        self.toolbar.set_project(name, self.state_model.dirty)

    # ---------------------------------------------------------------- project
    def new_project(self) -> None:
        if self.state_model.dirty and not messagebox.askyesno(
            "New project", "Discard the current dataset, configuration and runs?"
        ):
            return

        from utils.state import default_preprocessing

        self.state_model.clear_dataset()
        self.state_model.runs = []
        self.state_model.selected_model = None
        self.state_model.model_params = {}
        self.state_model.preprocessing = default_preprocessing(self.settings)
        self.state_model.tuning = {"strategy": "none", "n_iter": 20, "scoring": "auto", "space": {}}
        self.state_model.scenario = None
        self.state_model.project_path = None
        self.state_model.dirty = False

        self.state_model.bus.publish(RUNS_CHANGED, runs=[])
        for page in self.pages.values():
            try:
                page.on_show()
            except Exception:
                traceback.print_exc()
        self.navigate("data")
        self.state_model.status("New project")

    def open_project(self) -> None:
        path = filedialog.askopenfilename(
            title="Open project",
            initialdir=str(PROJECTS_DIR),
            filetypes=[("AI/ML Studio project", f"*{PROJECT_EXTENSION}"), ("All files", "*.*")],
        )
        if not path:
            return

        from persistence.project import load_project

        try:
            report = load_project(path, self.state_model)
        except Exception as exc:
            messagebox.showerror("Could not open the project", str(exc))
            return

        self.state_model.bus.publish(PROJECT_LOADED, path=path, report=report)
        self.state_model.bus.publish(RUNS_CHANGED, runs=self.state_model.runs)
        if self.state_model.dataset is not None:
            from utils.events import DATASET_LOADED

            self.state_model.bus.publish(DATASET_LOADED, dataset=self.state_model.dataset)

        for page in self.pages.values():
            try:
                page.on_show()
            except Exception:
                traceback.print_exc()

        self.settings.remember_project(path)
        message = (f"Loaded {report['runs_loaded']} run(s) and "
                   f"{report['models_loaded']} fitted model(s).")
        if report["warnings"]:
            message += "\n\nNotes:\n" + "\n".join(f"- {w}" for w in report["warnings"][:6])
        messagebox.showinfo("Project opened", message)
        self.navigate("data")
        self.state_model.status(f"Opened {Path(path).name}")

    def save_project(self) -> None:
        if self.state_model.project_path:
            self._write_project(self.state_model.project_path)
        else:
            self.save_project_as()

    def save_project_as(self) -> None:
        if self.state_model.dataset is None:
            messagebox.showinfo("Nothing to save", "Load a dataset first.")
            return
        name = self.state_model.dataset.name.replace(" ", "_")
        path = filedialog.asksaveasfilename(
            title="Save project",
            initialdir=str(PROJECTS_DIR),
            initialfile=f"{name}{PROJECT_EXTENSION}",
            defaultextension=PROJECT_EXTENSION,
            filetypes=[("AI/ML Studio project", f"*{PROJECT_EXTENSION}")],
        )
        if path:
            self._write_project(path)

    def _write_project(self, path: str) -> None:
        from persistence.project import save_project

        try:
            written = save_project(self.state_model, path)
        except Exception as exc:
            messagebox.showerror("Could not save the project", str(exc))
            return
        self.settings.remember_project(str(written))
        self._refresh_status()
        self.state_model.status(f"Saved {written.name}")
        messagebox.showinfo("Project saved", f"{written.name}\n\n"
                                             f"{len(self.state_model.runs)} run(s) included.")

    # ---------------------------------------------------------------- theming
    def _on_theme_change(self, value: str) -> None:
        self.apply_theme(value.lower())

    def toggle_theme(self) -> None:
        current = ctk.get_appearance_mode()
        self.apply_theme("light" if current == "Dark" else "dark")
        self.sidebar.theme_menu.set(self.settings.theme.capitalize())

    def apply_theme(self, mode: str) -> None:
        ctk.set_appearance_mode(mode)
        self.settings.theme = mode
        self.settings.save()

        resolved = ctk.get_appearance_mode()
        plots.apply_theme("light" if resolved == "Light" else "dark")

        for page in self.pages.values():
            try:
                page.refresh_theme()
            except Exception:
                traceback.print_exc()
        self.state_model.status(f"Switched to the {mode} theme")

    # ---------------------------------------------------------------- dialogs
    def open_settings(self) -> None:
        dialogs.SettingsDialog(self, self.settings, self._on_settings_applied)

    def _on_settings_applied(self, settings: Settings) -> None:
        set_global_seed(settings.random_seed)
        self.state_model.split.random_state = settings.random_seed
        self.apply_theme(settings.theme)
        self.sidebar.theme_menu.set(settings.theme.capitalize())
        for page in self.pages.values():
            try:
                page.on_show()
            except Exception:
                traceback.print_exc()
        self.state_model.status("Settings applied")

    def open_help(self) -> None:
        dialogs.HelpDialog(self)

    # ------------------------------------------------------------------ close
    def on_close(self) -> None:
        train_page = self.pages.get("train")
        job = getattr(train_page, "_job", None)
        if job is not None and getattr(job, "running", False):
            if not messagebox.askyesno("Training in progress",
                                       "A model is still training. Quit anyway?"):
                return
            job.cancel()

        if self.state_model.dirty:
            answer = messagebox.askyesnocancel(
                "Unsaved changes",
                "This project has unsaved changes.\n\nSave before closing?",
            )
            if answer is None:
                return
            if answer:
                self.save_project()

        try:
            from persistence.db import get_database

            get_database().close()
        except Exception:
            pass

        self.settings.save()
        self.destroy()


def run() -> None:
    app = StudioApp()
    app.mainloop()
