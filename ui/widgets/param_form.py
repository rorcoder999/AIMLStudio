"""Dynamic hyperparameter form generated from a model's :class:`ParamSpec` list.

Numeric parameters get a slider plus a synchronised entry box; choices get a
dropdown; booleans get a switch.  Log-scaled parameters slide in log space so the
useful range of a learning rate is evenly reachable.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import customtkinter as ctk

from models.registry import ModelSpec, ParamSpec


class ParamForm(ctk.CTkScrollableFrame):
    """Editable form for one model's hyperparameters."""

    def __init__(
        self,
        master: Any,
        *,
        on_change: Callable[[dict[str, Any]], None] | None = None,
        show_advanced: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, **kwargs)
        self.on_change = on_change
        self.show_advanced = show_advanced

        self.spec: ModelSpec | None = None
        self._widgets: dict[str, dict[str, Any]] = {}
        self._values: dict[str, Any] = {}
        self._suppress = False

        self.grid_columnconfigure(0, weight=1)
        self._empty = ctk.CTkLabel(
            self, text="Select a model to configure its hyperparameters.",
            text_color=("gray45", "gray60"), font=ctk.CTkFont(size=12),
        )
        self._empty.grid(row=0, column=0, pady=30, padx=20)

    # ------------------------------------------------------------------ build
    def load(self, spec: ModelSpec, values: dict[str, Any] | None = None) -> None:
        """Rebuild the form for ``spec``, pre-filled with ``values``."""
        for child in self.winfo_children():
            child.destroy()
        self._widgets.clear()

        self.spec = spec
        self._values = spec.coerce(values or {})

        row = 0
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=row, column=0, sticky="ew", padx=6, pady=(4, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text=spec.label, font=ctk.CTkFont(size=15, weight="bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header, text=f"{spec.family}  |  {spec.speed}", anchor="e",
            font=ctk.CTkFont(size=11), text_color=("gray40", "gray60"),
        ).grid(row=0, column=1, sticky="e")
        if spec.description:
            ctk.CTkLabel(
                header, text=spec.description, anchor="w", justify="left", wraplength=520,
                font=ctk.CTkFont(size=11), text_color=("gray35", "gray65"),
            ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))
        row += 1

        basic = [p for p in spec.params if not p.advanced]
        advanced = [p for p in spec.params if p.advanced]

        for param in basic:
            row = self._add_param(param, row)

        if advanced:
            toggle = ctk.CTkSwitch(
                self, text=f"Show {len(advanced)} advanced parameter(s)",
                command=self._toggle_advanced, font=ctk.CTkFont(size=11),
            )
            toggle.grid(row=row, column=0, sticky="w", padx=10, pady=(12, 4))
            if self.show_advanced:
                toggle.select()
            self._advanced_toggle = toggle
            row += 1

            container = ctk.CTkFrame(self, fg_color="transparent")
            container.grid(row=row, column=0, sticky="ew", padx=0)
            container.grid_columnconfigure(0, weight=1)
            self._advanced_container = container
            inner_row = 0
            for param in advanced:
                inner_row = self._add_param(param, inner_row, parent=container)
            if not self.show_advanced:
                container.grid_remove()
            row += 1

        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=row, column=0, sticky="ew", padx=6, pady=(14, 6))
        ctk.CTkButton(
            actions, text="Reset to defaults", width=140, height=28,
            command=self.reset, font=ctk.CTkFont(size=11),
        ).pack(side="left")

    def _toggle_advanced(self) -> None:
        if self._advanced_toggle.get():
            self._advanced_container.grid()
        else:
            self._advanced_container.grid_remove()

    def _add_param(self, param: ParamSpec, row: int, parent: Any = None) -> int:
        parent = parent or self
        container = ctk.CTkFrame(parent, fg_color=("gray92", "gray17"), corner_radius=8)
        container.grid(row=row, column=0, sticky="ew", padx=6, pady=4)
        container.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            container, text=param.label, anchor="w", font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 2))

        if param.help:
            ctk.CTkLabel(
                container, text=param.help, anchor="w", justify="left", wraplength=460,
                font=ctk.CTkFont(size=10), text_color=("gray40", "gray60"),
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=10)

        current = self._values.get(param.name, param.default)
        entry_row = 2

        if param.kind == "bool":
            switch = ctk.CTkSwitch(
                container, text="", command=lambda p=param: self._on_switch(p),
            )
            switch.grid(row=entry_row, column=0, sticky="w", padx=10, pady=(4, 10))
            if current:
                switch.select()
            self._widgets[param.name] = {"kind": "bool", "switch": switch}

        elif param.kind == "choice":
            values = [_label_of(c) for c in param.choices]
            menu = ctk.CTkOptionMenu(
                container, values=values or ["-"], width=220,
                command=lambda value, p=param: self._on_choice(p, value),
            )
            menu.set(_label_of(current))
            menu.grid(row=entry_row, column=0, sticky="w", padx=10, pady=(4, 10))
            self._widgets[param.name] = {"kind": "choice", "menu": menu}

        else:
            low = float(param.low if param.low is not None else 0.0)
            high = float(param.high if param.high is not None else max(1.0, float(current) * 2))
            steps = self._slider_steps(param, low, high)

            slider = ctk.CTkSlider(
                container, from_=0.0, to=1.0, number_of_steps=steps,
                command=lambda value, p=param: self._on_slider(p, value),
            )
            slider.grid(row=entry_row, column=0, columnspan=1, sticky="ew", padx=(10, 8), pady=(6, 10))
            container.grid_columnconfigure(0, weight=1)

            entry = ctk.CTkEntry(container, width=110, justify="right")
            entry.insert(0, _format_number(current, param))
            entry.grid(row=entry_row, column=1, sticky="e", padx=(0, 10), pady=(6, 10))
            entry.bind("<Return>", lambda _e, p=param: self._on_entry(p))
            entry.bind("<FocusOut>", lambda _e, p=param: self._on_entry(p))

            self._widgets[param.name] = {
                "kind": "number", "slider": slider, "entry": entry, "low": low, "high": high,
            }
            slider.set(self._to_fraction(param, float(current), low, high))

            bounds = ctk.CTkLabel(
                container,
                text=f"range {_format_number(low, param)} - {_format_number(high, param)}"
                     + ("  (log scale)" if param.log_scale else ""),
                font=ctk.CTkFont(size=9), text_color=("gray50", "gray55"), anchor="w",
            )
            bounds.grid(row=entry_row + 1, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 6))

        return row + 1

    @staticmethod
    def _slider_steps(param: ParamSpec, low: float, high: float) -> int:
        if param.kind == "int":
            return int(min(max(high - low, 1), 400))
        return 200

    # ---------------------------------------------------------------- events
    def _to_fraction(self, param: ParamSpec, value: float, low: float, high: float) -> float:
        """Map a real value to the slider's 0-1 position, honouring log scaling."""
        if high <= low:
            return 0.0
        if param.log_scale and low > 0 and value > 0:
            return float(
                (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
            )
        return float((value - low) / (high - low))

    def _from_fraction(self, param: ParamSpec, fraction: float, low: float, high: float) -> float:
        fraction = min(max(fraction, 0.0), 1.0)
        if param.log_scale and low > 0:
            value = math.exp(math.log(low) + fraction * (math.log(high) - math.log(low)))
        else:
            value = low + fraction * (high - low)
        return float(round(value) if param.kind == "int" else value)

    def _on_slider(self, param: ParamSpec, fraction: float) -> None:
        if self._suppress:
            return
        widget = self._widgets[param.name]
        value = param.clamp(self._from_fraction(param, float(fraction), widget["low"], widget["high"]))
        self._values[param.name] = value

        self._suppress = True
        widget["entry"].delete(0, "end")
        widget["entry"].insert(0, _format_number(value, param))
        self._suppress = False
        self._notify()

    def _on_entry(self, param: ParamSpec) -> None:
        if self._suppress:
            return
        widget = self._widgets[param.name]
        raw = widget["entry"].get().strip().replace(",", "")
        try:
            value = param.clamp(float(raw))
        except ValueError:
            value = self._values.get(param.name, param.default)

        self._values[param.name] = value
        self._suppress = True
        widget["entry"].delete(0, "end")
        widget["entry"].insert(0, _format_number(value, param))
        widget["slider"].set(self._to_fraction(param, float(value), widget["low"], widget["high"]))
        self._suppress = False
        self._notify()

    def _on_choice(self, param: ParamSpec, label: str) -> None:
        for choice in param.choices:
            if _label_of(choice) == label:
                self._values[param.name] = choice
                break
        self._notify()

    def _on_switch(self, param: ParamSpec) -> None:
        self._values[param.name] = bool(self._widgets[param.name]["switch"].get())
        self._notify()

    def _notify(self) -> None:
        if self.on_change and not self._suppress:
            self.on_change(dict(self._values))

    # ----------------------------------------------------------------- access
    def get_values(self) -> dict[str, Any]:
        return dict(self._values)

    def set_values(self, values: dict[str, Any]) -> None:
        """Programmatically apply values, e.g. after a hyperparameter search."""
        if self.spec is None:
            return
        self.load(self.spec, values)
        self._notify()

    def reset(self) -> None:
        if self.spec is not None:
            self.load(self.spec, self.spec.defaults())
            self._notify()


def _label_of(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _format_number(value: Any, param: ParamSpec) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if param.kind == "int":
        return str(int(round(number)))
    if number != 0 and (abs(number) < 1e-3 or abs(number) >= 1e6):
        return f"{number:.2e}"
    text = f"{number:.6f}".rstrip("0").rstrip(".")
    return text or "0"
