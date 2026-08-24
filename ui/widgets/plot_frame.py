"""Embed matplotlib figures in CustomTkinter, with a toolbar and PNG export."""

from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from evaluation import plots


class PlotFrame(ctk.CTkFrame):
    """A single embedded chart.

    ``show`` accepts either a ready ``Figure`` or a zero-argument builder.  Using
    a builder means the chart is only drawn when it is actually displayed, and it
    can be redrawn on a theme change.
    """

    def __init__(
        self,
        master: Any,
        *,
        toolbar: bool = True,
        placeholder: str = "No chart yet.",
        **kwargs: Any,
    ) -> None:
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._builder: Callable[[], Figure] | None = None
        self._figure: Figure | None = None
        self._canvas: FigureCanvasTkAgg | None = None
        self._toolbar_widget: NavigationToolbar2Tk | None = None
        self._want_toolbar = toolbar
        self._placeholder_text = placeholder

        self._placeholder = ctk.CTkLabel(
            self, text=placeholder, text_color=("gray45", "gray60"),
            font=ctk.CTkFont(size=12), wraplength=420,
        )
        self._placeholder.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        # The toolbar strip is created once and reused. Destroying and rebuilding
        # a CTkFrame on every redraw leaves pending <Configure> events pointing at
        # a dead widget, which CustomTkinter then crashes on.
        self._toolbar_strip = ctk.CTkFrame(self, fg_color="transparent", height=34)
        if toolbar:
            self._toolbar_strip.grid(row=1, column=0, sticky="ew")
            self._toolbar_strip.grid_remove()
            self._save_button = ctk.CTkButton(
                self._toolbar_strip, text="Save PNG", width=80, height=26,
                command=self.save_png, font=ctk.CTkFont(size=11),
            )
            self._save_button.pack(side="right", padx=6, pady=3)

    # -------------------------------------------------------------- rendering
    def show(self, figure_or_builder: Figure | Callable[[], Figure]) -> None:
        if callable(figure_or_builder) and not isinstance(figure_or_builder, Figure):
            self._builder = figure_or_builder
            try:
                figure = self._builder()
            except Exception as exc:
                self.show_message(f"Could not draw this chart:\n{exc}")
                return
        else:
            self._builder = None
            figure = figure_or_builder  # type: ignore[assignment]
        self._render_figure(figure)

    def show_message(self, text: str) -> None:
        """Replace the chart with an explanatory placeholder."""
        self._builder = None
        self._clear_canvas()
        self._placeholder.configure(text=text)
        self._placeholder.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

    def clear(self) -> None:
        self.show_message(self._placeholder_text)

    def refresh(self) -> None:
        """Redraw from the stored builder, e.g. after a theme switch."""
        if self._builder is not None:
            try:
                self._render_figure(self._builder())
            except Exception as exc:
                self.show_message(f"Could not redraw this chart:\n{exc}")

    # NOTE: not named _draw - CTkBaseClass already defines that for its own
    # rendering, and overriding it breaks every CustomTkinter redraw.
    def _render_figure(self, figure: Figure) -> None:
        self._clear_canvas()
        self._placeholder.grid_forget()
        self._figure = figure

        self._canvas = FigureCanvasTkAgg(figure, master=self)
        widget = self._canvas.get_tk_widget()
        widget.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        self._canvas.draw()

        if self._want_toolbar:
            self._toolbar_strip.grid()
            self._toolbar_widget = NavigationToolbar2Tk(
                self._canvas, self._toolbar_strip, pack_toolbar=False
            )
            self._toolbar_widget.update()
            self._toolbar_widget.pack(side="left", padx=4)
            self._style_toolbar()

    def _style_toolbar(self) -> None:
        """Recolour the Tk toolbar, which does not follow the CTk theme."""
        if self._toolbar_widget is None:
            return
        dark = ctk.get_appearance_mode() == "Dark"
        background = "#2B2B2B" if dark else "#EBEBEB"
        try:
            self._toolbar_widget.configure(background=background)
            for child in self._toolbar_widget.winfo_children():
                try:
                    child.configure(background=background)
                except Exception:
                    pass
        except Exception:
            pass

    def _clear_canvas(self) -> None:
        """Tear down the current chart in an order Tk and matplotlib both survive.

        The toolbar registers motion callbacks on the canvas, so it has to go
        first and its callbacks be dropped; otherwise a mouse event arriving
        between the two destroys targets a widget that no longer exists.
        """
        if self._canvas is not None:
            try:
                self._canvas.callbacks.callbacks.clear()
            except Exception:
                pass

        if self._toolbar_widget is not None:
            try:
                self._toolbar_widget.destroy()
            except Exception:
                pass
            self._toolbar_widget = None
            if self._want_toolbar:
                self._toolbar_strip.grid_remove()

        if self._canvas is not None:
            try:
                self._canvas.get_tk_widget().destroy()
            except Exception:
                pass
            self._canvas = None

        if self._figure is not None:
            try:
                self._figure.clear()
            except Exception:
                pass
            self._figure = None

    # ----------------------------------------------------------------- export
    def save_png(self) -> None:
        if self._figure is None:
            messagebox.showinfo("Nothing to save", "There is no chart on screen yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            title="Save chart",
        )
        if not path:
            return
        try:
            self._figure.savefig(path, dpi=160, bbox_inches="tight",
                                 facecolor=self._figure.get_facecolor())
            messagebox.showinfo("Chart saved", f"Written to:\n{Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Could not save", str(exc))

    @property
    def figure(self) -> Figure | None:
        return self._figure


class PlotTabs(ctk.CTkTabview):
    """A tab strip of lazily-drawn charts."""

    def __init__(self, master: Any, tabs: list[str], **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.frames: dict[str, PlotFrame] = {}
        self._builders: dict[str, Callable[[], Figure]] = {}
        self._drawn: set[str] = set()

        for name in tabs:
            self.add(name)
            self.tab(name).grid_columnconfigure(0, weight=1)
            self.tab(name).grid_rowconfigure(0, weight=1)
            frame = PlotFrame(self.tab(name), fg_color="transparent")
            frame.grid(row=0, column=0, sticky="nsew")
            self.frames[name] = frame

        self.configure(command=self._on_tab_changed)

    def set_builder(self, tab: str, builder: Callable[[], Figure]) -> None:
        """Register a chart builder; it runs the first time the tab is opened."""
        self._builders[tab] = builder
        self._drawn.discard(tab)
        if self.get() == tab:
            self._draw_tab(tab)

    def show_message(self, tab: str, text: str) -> None:
        self._builders.pop(tab, None)
        self._drawn.discard(tab)
        if tab in self.frames:
            self.frames[tab].show_message(text)

    def clear_all(self, message: str = "Train a model to see this chart.") -> None:
        self._builders.clear()
        self._drawn.clear()
        for frame in self.frames.values():
            frame.show_message(message)

    def set(self, name: str) -> None:  # noqa: A003 - matches CTkTabview's API
        """Select a tab programmatically and draw it.

        ``CTkTabview.set`` bypasses the ``command`` callback, so switching tabs
        from code would leave the lazy chart builder unrun and the pane blank -
        which is what the SHAP and permutation buttons do.
        """
        super().set(name)
        self._draw_tab(name)

    def _on_tab_changed(self) -> None:
        self._draw_tab(self.get())

    def _draw_tab(self, tab: str) -> None:
        # Also avoiding the name _draw, which CTkTabview uses internally.
        if tab in self._drawn or tab not in self._builders:
            return
        self._drawn.add(tab)
        self.frames[tab].show(self._builders[tab])

    def refresh_theme(self) -> None:
        plots.apply_theme("light" if ctk.get_appearance_mode() == "Light" else "dark")
        self._drawn.clear()
        for name, frame in self.frames.items():
            if name in self._builders:
                if self.get() == name:
                    self._draw_tab(name)
                else:
                    frame.show_message("Reopen this tab to redraw with the new theme.")
