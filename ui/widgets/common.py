"""Small shared UI building blocks: cards, collapsible sections, log panes."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import customtkinter as ctk

ACCENT = ("#3B8ED0", "#1F6AA5")
SUCCESS = ("#2E9E5B", "#2FA360")
WARNING = ("#D68910", "#E08E0B")
DANGER = ("#C0392B", "#D64541")
MUTED = ("gray45", "gray60")


class Card(ctk.CTkFrame):
    """A titled panel used to group related controls."""

    def __init__(
        self, master: Any, title: str = "", subtitle: str = "", *, padding: int = 12, **kwargs: Any
    ) -> None:
        kwargs.setdefault("corner_radius", 10)
        kwargs.setdefault("fg_color", ("gray94", "gray16"))
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)

        self._row = 0
        if title:
            header = ctk.CTkFrame(self, fg_color="transparent")
            header.grid(row=0, column=0, sticky="ew", padx=padding, pady=(padding, 4))
            header.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                header, text=title, anchor="w", font=ctk.CTkFont(size=14, weight="bold"),
            ).grid(row=0, column=0, sticky="w")
            self.header = header
            if subtitle:
                ctk.CTkLabel(
                    header, text=subtitle, anchor="w", justify="left", wraplength=560,
                    font=ctk.CTkFont(size=11), text_color=MUTED,
                ).grid(row=1, column=0, sticky="w", pady=(2, 0))
            self._row = 1

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=self._row, column=0, sticky="nsew", padx=padding, pady=(4, padding))
        self.body.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(self._row, weight=1)


class CollapsibleSection(ctk.CTkFrame):
    """A section with a clickable header that expands and collapses its body."""

    def __init__(
        self, master: Any, title: str, *, expanded: bool = False,
        badge: str = "", **kwargs: Any,
    ) -> None:
        kwargs.setdefault("corner_radius", 8)
        kwargs.setdefault("fg_color", ("gray94", "gray16"))
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)

        self._expanded = expanded
        self._title = title

        self._button = ctk.CTkButton(
            self, text=self._header_text(), anchor="w", height=34,
            fg_color="transparent", hover_color=("gray86", "gray23"),
            text_color=("gray10", "gray90"), font=ctk.CTkFont(size=12, weight="bold"),
            command=self.toggle,
        )
        self._button.grid(row=0, column=0, sticky="ew", padx=2, pady=2)

        self._badge_label: ctk.CTkLabel | None = None
        if badge:
            self.set_badge(badge)

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 8))
        self.body.grid_columnconfigure(0, weight=1)
        if not expanded:
            self.body.grid_remove()

    def _header_text(self) -> str:
        return f"{'v' if self._expanded else '>'}   {self._title}"

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._button.configure(text=self._header_text())
        if self._expanded:
            self.body.grid()
        else:
            self.body.grid_remove()

    def expand(self) -> None:
        if not self._expanded:
            self.toggle()

    def set_badge(self, text: str) -> None:
        self._button.configure(text=f"{self._header_text()}      [{text}]" if text else self._header_text())


class StatBadge(ctk.CTkFrame):
    """A large value with a small caption, used for headline metrics."""

    def __init__(self, master: Any, label: str, value: str = "-", **kwargs: Any) -> None:
        kwargs.setdefault("corner_radius", 8)
        kwargs.setdefault("fg_color", ("gray90", "gray20"))
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)

        self._value = ctk.CTkLabel(
            self, text=value, font=ctk.CTkFont(size=20, weight="bold"), anchor="center",
        )
        self._value.grid(row=0, column=0, padx=14, pady=(10, 0), sticky="ew")
        ctk.CTkLabel(
            self, text=label.upper(), font=ctk.CTkFont(size=9), text_color=MUTED, anchor="center",
        ).grid(row=1, column=0, padx=14, pady=(0, 10), sticky="ew")

    def set(self, value: str, colour: tuple[str, str] | None = None) -> None:
        self._value.configure(text=value)
        if colour:
            self._value.configure(text_color=colour)


class LogPane(ctk.CTkTextbox):
    """A read-only, timestamped, auto-scrolling log."""

    def __init__(self, master: Any, **kwargs: Any) -> None:
        kwargs.setdefault("font", ctk.CTkFont(family="Consolas", size=11))
        kwargs.setdefault("wrap", "word")
        super().__init__(master, **kwargs)
        self.configure(state="disabled")

    def write(self, message: str, *, level: str = "info") -> None:
        prefix = {"info": "  ", "warn": "! ", "error": "X ", "ok": "+ "}.get(level, "  ")
        stamp = time.strftime("%H:%M:%S")
        self.configure(state="normal")
        self.insert("end", f"[{stamp}] {prefix}{message}\n")
        self.see("end")
        self.configure(state="disabled")

    def clear(self) -> None:
        self.configure(state="normal")
        self.delete("1.0", "end")
        self.configure(state="disabled")

    def dump(self) -> str:
        return self.get("1.0", "end").strip()


class LabelledControl(ctk.CTkFrame):
    """A caption above a control, laid out consistently across pages."""

    def __init__(
        self, master: Any, label: str, *, hint: str = "", **kwargs: Any
    ) -> None:
        kwargs.setdefault("fg_color", "transparent")
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self, text=label, anchor="w", font=ctk.CTkFont(size=11, weight="bold"),
        ).grid(row=0, column=0, sticky="w")
        if hint:
            ctk.CTkLabel(
                self, text=hint, anchor="w", justify="left", wraplength=420,
                font=ctk.CTkFont(size=10), text_color=MUTED,
            ).grid(row=2, column=0, sticky="w", pady=(1, 0))
        self.slot = ctk.CTkFrame(self, fg_color="transparent")
        self.slot.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        self.slot.grid_columnconfigure(0, weight=1)


def option_menu(
    master: Any,
    values: Sequence[str],
    *,
    initial: str | None = None,
    command: Callable[[str], None] | None = None,
    width: int = 200,
) -> ctk.CTkOptionMenu:
    """A CTkOptionMenu that tolerates an empty value list."""
    items = [str(v) for v in values] or ["-"]
    menu = ctk.CTkOptionMenu(master, values=items, command=command, width=width)
    menu.set(str(initial) if initial in items else items[0])
    return menu


def info_banner(master: Any, text: str, *, kind: str = "info", **kwargs: Any) -> ctk.CTkLabel:
    """A coloured one-line notice."""
    colours = {
        "info": (("#D6E9F8", "#1A3A52"), ("#0B3D62", "#9CCBEE")),
        "warn": (("#FCF0D4", "#4A3A12"), ("#7A5B08", "#F0C862")),
        "error": (("#FADBD8", "#4A1F1B"), ("#8B2A20", "#F2A79E")),
        "ok": (("#D6F5E3", "#123A24"), ("#14663C", "#8FE0B4")),
    }
    background, foreground = colours.get(kind, colours["info"])
    label = ctk.CTkLabel(
        master, text=text, anchor="w", justify="left", wraplength=kwargs.pop("wraplength", 700),
        fg_color=background, text_color=foreground, corner_radius=6,
        font=ctk.CTkFont(size=11), **kwargs,
    )
    return label


def bullet_list(master: Any, items: Sequence[str], *, bullet: str = "•") -> ctk.CTkFrame:
    frame = ctk.CTkFrame(master, fg_color="transparent")
    frame.grid_columnconfigure(0, weight=1)
    for index, item in enumerate(items):
        ctk.CTkLabel(
            frame, text=f"{bullet}  {item}", anchor="w", justify="left", wraplength=640,
            font=ctk.CTkFont(size=11),
        ).grid(row=index, column=0, sticky="w", pady=1)
    return frame


def busy_cursor(widget: Any, busy: bool) -> None:
    try:
        widget.configure(cursor="watch" if busy else "")
        widget.update_idletasks()
    except Exception:
        pass
