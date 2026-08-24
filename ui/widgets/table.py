"""A scrollable data table built on ``ttk.Treeview``.

CustomTkinter has no table widget, so this wraps Treeview, restyles it to match
the active theme, and adds sorting plus a virtualised row window so previewing a
million-row CSV stays instant.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Sequence

import customtkinter as ctk
import pandas as pd

MAX_RENDERED_ROWS = 500


class DataTable(ctk.CTkFrame):
    """Sortable, scrollable table fed from a DataFrame or a list of dicts."""

    def __init__(
        self,
        master: Any,
        *,
        height: int = 12,
        on_select: Callable[[dict[str, Any]], None] | None = None,
        show_index: bool = False,
        striped: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, **kwargs)
        self.on_select = on_select
        self.show_index = show_index
        self.striped = striped

        self._frame: pd.DataFrame = pd.DataFrame()
        self._sort_column: str | None = None
        self._sort_descending = False
        self._row_lookup: dict[str, dict[str, Any]] = {}

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ttk resolves a custom style's layout from its *suffix*, so the unique
        # part has to be a prefix: "AIML12345.Treeview", never "AIML.Treeview.12345".
        self._style_name = f"AIML{id(self)}.Treeview"
        self._apply_style()

        self.tree = ttk.Treeview(self, show="headings", height=height, style=self._style_name)
        self.tree.grid(row=0, column=0, sticky="nsew")

        vertical = ctk.CTkScrollbar(self, command=self.tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ctk.CTkScrollbar(self, orientation="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)

        self.tree.bind("<<TreeviewSelect>>", self._handle_select)

    # ------------------------------------------------------------- appearance
    def _apply_style(self) -> None:
        dark = ctk.get_appearance_mode() == "Dark"
        background = "#2B2B2B" if dark else "#FFFFFF"
        foreground = "#E8E8E8" if dark else "#1A1A1A"
        heading_bg = "#1F6AA5" if dark else "#3B8ED0"
        stripe = "#333333" if dark else "#F2F6FA"
        selected = "#144870" if dark else "#BBDDF5"

        style = ttk.Style()
        try:
            style.theme_use("clam")     # the only built-in theme that honours colours
        except tk.TclError:
            pass

        style.configure(
            self._style_name,
            background=background,
            foreground=foreground,
            fieldbackground=background,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 10),
        )
        heading_style = f"{self._style_name}.Heading"
        style.configure(
            heading_style,
            background=heading_bg,
            foreground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
        )
        style.map(heading_style, background=[("active", heading_bg)])
        style.map(
            self._style_name,
            background=[("selected", selected)],
            foreground=[("selected", "#FFFFFF" if dark else "#000000")],
        )
        self._stripe_colour = stripe
        self._base_colour = background

    def refresh_theme(self) -> None:
        self._apply_style()
        if not self._frame.empty:
            self._render()

    # ------------------------------------------------------------------- data
    def set_dataframe(self, frame: pd.DataFrame, *, max_rows: int = MAX_RENDERED_ROWS) -> None:
        """Display a DataFrame, rendering at most ``max_rows`` of it."""
        self._frame = frame.reset_index(drop=not self.show_index)
        self._max_rows = max_rows
        self._sort_column = None
        self._render()

    def set_rows(self, rows: Sequence[dict[str, Any]], *, max_rows: int = MAX_RENDERED_ROWS) -> None:
        self.set_dataframe(pd.DataFrame(list(rows)), max_rows=max_rows)

    def clear(self) -> None:
        self._frame = pd.DataFrame()
        self._row_lookup.clear()
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = ()

    def _render(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._row_lookup.clear()

        frame = self._frame
        if frame.empty:
            self.tree["columns"] = ()
            return

        # Display names are stringified, but widths are measured against the real
        # column by position - a frame can carry non-string or duplicate labels.
        columns = [str(c) for c in frame.columns]
        self.tree["columns"] = columns
        for position, column in enumerate(columns):
            marker = ""
            if column == self._sort_column:
                marker = "  v" if self._sort_descending else "  ^"
            self.tree.heading(
                column, text=f"{column}{marker}",
                command=lambda c=column: self._sort_by(c),
            )
            self.tree.column(
                column, width=self._column_width(frame, position, column),
                anchor="w", stretch=False,
            )

        visible = frame.head(getattr(self, "_max_rows", MAX_RENDERED_ROWS))
        for position, (_, row) in enumerate(visible.iterrows()):
            values = [_format_cell(v) for v in row.to_list()]
            tag = "odd" if (self.striped and position % 2) else "even"
            item = self.tree.insert("", "end", values=values, tags=(tag,))
            self._row_lookup[item] = {str(k): v for k, v in row.items()}

        self.tree.tag_configure("odd", background=self._stripe_colour)
        self.tree.tag_configure("even", background=self._base_colour)

    @staticmethod
    def _column_width(frame: pd.DataFrame, position: int, label: str) -> int:
        try:
            sample = frame.iloc[:60, position]
            widest = max([len(label)] + [len(str(value)) for value in sample])
        except Exception:
            widest = len(label)
        return int(min(max(widest * 8 + 24, 70), 320))

    def _sort_by(self, column: str) -> None:
        if self._frame.empty or column not in self._frame.columns:
            return
        self._sort_descending = not self._sort_descending if self._sort_column == column else False
        self._sort_column = column
        try:
            self._frame = self._frame.sort_values(
                column, ascending=not self._sort_descending, kind="stable",
                key=lambda s: pd.to_numeric(s, errors="coerce") if _mostly_numeric(s) else s.astype(str),
            )
        except (TypeError, ValueError):
            return
        self._render()

    def _handle_select(self, _event: Any) -> None:
        if self.on_select is None:
            return
        selection = self.tree.selection()
        if selection and selection[0] in self._row_lookup:
            self.on_select(self._row_lookup[selection[0]])

    def selected_row(self) -> dict[str, Any] | None:
        selection = self.tree.selection()
        return self._row_lookup.get(selection[0]) if selection else None

    @property
    def row_count(self) -> int:
        return len(self._frame)

    @property
    def rendered_count(self) -> int:
        return len(self._row_lookup)


def _format_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return f"{int(value):,}"
        if abs(value) >= 1e6 or (value != 0 and abs(value) < 1e-4):
            return f"{value:.4e}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}"
    text = str(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _mostly_numeric(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    converted = pd.to_numeric(series, errors="coerce")
    return bool(converted.notna().mean() > 0.8)
