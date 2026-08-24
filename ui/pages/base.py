"""Base class for the main-panel pages."""

from __future__ import annotations

from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from utils.state import AppState


class Page(ctk.CTkFrame):
    """One screen in the main panel.

    Subclasses build their widgets in :meth:`build` and refresh themselves in
    :meth:`on_show`, which the shell calls every time the page becomes visible.
    """

    title: str = "Page"
    subtitle: str = ""

    def __init__(self, master: Any, state: AppState, **kwargs: Any) -> None:
        kwargs.setdefault("fg_color", "transparent")
        super().__init__(master, **kwargs)
        self.state = state
        self.bus = state.bus
        self._built = False
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._header = ctk.CTkFrame(self, fg_color="transparent")
        self._header.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        self._header.grid_columnconfigure(0, weight=1)

        self._title_label = ctk.CTkLabel(
            self._header, text=self.title, anchor="w",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self._title_label.grid(row=0, column=0, sticky="w")

        self._subtitle_label = ctk.CTkLabel(
            self._header, text=self.subtitle, anchor="w", justify="left", wraplength=820,
            font=ctk.CTkFont(size=11), text_color=("gray40", "gray60"),
        )
        self._subtitle_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=1, column=0, sticky="nsew", padx=16, pady=(4, 12))
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

    # ------------------------------------------------------------- lifecycle
    def ensure_built(self) -> None:
        if not self._built:
            self._built = True
            self.build()

    def build(self) -> None:  # pragma: no cover - overridden
        """Create the page's widgets. Called once, lazily."""

    def on_show(self) -> None:
        """Called every time the page is displayed."""

    def refresh_theme(self) -> None:
        """Called after the appearance mode changes."""

    # ---------------------------------------------------------------- helpers
    def set_subtitle(self, text: str) -> None:
        self._subtitle_label.configure(text=text)

    def header_action(self, widget: ctk.CTkBaseClass, column: int = 1) -> None:
        """Place a control on the right-hand side of the page header."""
        widget.grid(row=0, column=column, rowspan=2, sticky="e", padx=(8, 0))

    def status(self, message: str) -> None:
        self.state.status(message)

    def navigate(self, page_key: str) -> None:
        from utils.events import NAVIGATE

        self.bus.publish(NAVIGATE, page=page_key)

    # ------------------------------------------------------------- guard rails
    def require_dataset(self, *, quiet: bool = False) -> bool:
        if self.state.dataset is not None:
            return True
        if not quiet:
            messagebox.showinfo(
                "No data loaded",
                "Load a dataset first.\n\nUse Data > Load file, or pick a ready-made "
                "scenario from the toolbar.",
            )
        return False

    def require_target(self, *, quiet: bool = False) -> bool:
        if not self.require_dataset(quiet=quiet):
            return False
        if self.state.task == "clustering":
            return True
        if self.state.dataset and self.state.dataset.target:
            return True
        if not quiet:
            messagebox.showinfo(
                "No target selected",
                "Choose the column you want to predict on the Data page.",
            )
        return False

    def require_runs(self, *, quiet: bool = False) -> bool:
        if self.state.runs:
            return True
        if not quiet:
            messagebox.showinfo(
                "No trained models",
                "Train a model first - go to Train & Evaluate and press Start training.",
            )
        return False

    def show_error(self, title: str, exc: Exception | str) -> None:
        messagebox.showerror(title, str(exc))
        self.status(f"{title}: {str(exc).splitlines()[0]}")
