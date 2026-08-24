"""Preprocessing page: build the pipeline step by step and preview the result."""

from __future__ import annotations

from tkinter import messagebox
from typing import Any

import customtkinter as ctk

from preprocessing import pipeline as pp
from ui.pages.base import Page
from ui.widgets import Card, CollapsibleSection, DataTable, bullet_list, info_banner, option_menu
from utils import optional
from utils.events import DATASET_LOADED, PREPROCESSING_CHANGED


class PreprocessPage(Page):
    title = "Preprocessing"
    subtitle = ("Everything configured here is fitted inside the training fold only, so no "
                "information leaks from the test set.")

    def build(self) -> None:
        self.content.grid_columnconfigure(0, weight=3)
        self.content.grid_columnconfigure(1, weight=2)
        self.content.grid_rowconfigure(0, weight=1)

        self._builder = ctk.CTkScrollableFrame(self.content, label_text="Pipeline builder")
        self._builder.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._builder.grid_columnconfigure(0, weight=1)

        right = ctk.CTkFrame(self.content, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        summary = Card(right, "Configured steps", "Applied in this order during training.")
        summary.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._summary_box = ctk.CTkTextbox(summary.body, height=190, wrap="word",
                                           font=ctk.CTkFont(size=11))
        self._summary_box.grid(row=0, column=0, sticky="ew")
        self._summary_box.configure(state="disabled")

        preview = Card(right, "Transformed preview", "The first rows after preprocessing.")
        preview.grid(row=1, column=0, sticky="nsew")
        preview.body.grid_rowconfigure(1, weight=1)
        ctk.CTkButton(preview.body, text="Run preview", width=130,
                      command=self.run_preview).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self._preview_table = DataTable(preview.body, height=10)
        self._preview_table.grid(row=1, column=0, sticky="nsew")
        self._preview_note = ctk.CTkLabel(
            preview.body, text="", anchor="w", justify="left", wraplength=380,
            font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"),
        )
        self._preview_note.grid(row=2, column=0, sticky="w", pady=(4, 0))

        self._build_sections()
        self.bus.subscribe(DATASET_LOADED, lambda **_: self.on_show())

    # --------------------------------------------------------------- sections
    def _build_sections(self) -> None:
        config = self.state.preprocessing
        row = 0

        # ------------------------------------------------- columns to drop
        section = CollapsibleSection(self._builder, "Columns", expanded=True)
        section.grid(row=row, column=0, sticky="ew", pady=4)
        ctk.CTkLabel(section.body, text="Untick a column to exclude it from training.",
                     font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"),
                     anchor="w").grid(row=0, column=0, sticky="w", pady=(0, 4))
        self._columns_holder = ctk.CTkScrollableFrame(section.body, height=150, fg_color="transparent")
        self._columns_holder.grid(row=1, column=0, sticky="ew")
        self._columns_holder.grid_columnconfigure((0, 1, 2), weight=1)
        self._column_switches: dict[str, ctk.CTkCheckBox] = {}
        row += 1

        # -------------------------------------------------------- numeric
        section = CollapsibleSection(self._builder, "Numeric features", expanded=True)
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._numeric_impute = self._labelled_menu(
            body, 0, "Missing values", list(pp.NUMERIC_IMPUTERS.values()),
            pp.NUMERIC_IMPUTERS[config["numeric_impute"]],
            lambda v: self._set("numeric_impute", _key_for(pp.NUMERIC_IMPUTERS, v)),
        )
        self._scaler = self._labelled_menu(
            body, 1, "Scaling", list(pp.SCALER_LABELS.values()),
            pp.SCALER_LABELS[config["scaler"]],
            lambda v: self._set("scaler", _key_for(pp.SCALER_LABELS, v)),
        )
        self._poly = self._labelled_menu(
            body, 2, "Polynomial features", ["Off", "Degree 2", "Degree 3", "Degree 2 (interactions only)"],
            "Off", self._on_poly,
        )
        row += 1

        # ---------------------------------------------------- categorical
        section = CollapsibleSection(self._builder, "Categorical features", expanded=True)
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._categorical_impute = self._labelled_menu(
            body, 0, "Missing values", list(pp.CATEGORICAL_IMPUTERS.values()),
            pp.CATEGORICAL_IMPUTERS[config["categorical_impute"]],
            lambda v: self._set("categorical_impute", _key_for(pp.CATEGORICAL_IMPUTERS, v)),
        )
        self._encoder = self._labelled_menu(
            body, 1, "Encoding", list(pp.ENCODERS.values()), pp.ENCODERS[config["encoder"]],
            lambda v: self._set("encoder", _key_for(pp.ENCODERS, v)),
        )
        info_banner(
            body, "Unseen categories at prediction time are handled automatically: one-hot maps them "
                  "to the infrequent bucket, ordinal to -1, frequency to 0.",
            kind="info", wraplength=520,
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0), ipady=6, ipadx=8)
        row += 1

        # -------------------------------------------------------- outliers
        section = CollapsibleSection(self._builder, "Outliers")
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._outlier_method = self._labelled_menu(
            body, 0, "Detection", list(pp.OUTLIER_METHODS.values()),
            pp.OUTLIER_METHODS[config["outliers"]["method"]],
            lambda v: self._set_nested("outliers", "method", _key_for(pp.OUTLIER_METHODS, v)),
        )
        self._outlier_action = self._labelled_menu(
            body, 1, "Action", ["Clip to bounds", "Remove rows"],
            "Clip to bounds" if config["outliers"]["action"] == "clip" else "Remove rows",
            lambda v: self._set_nested("outliers", "action", "clip" if v.startswith("Clip") else "remove"),
        )
        self._outlier_threshold = self._labelled_slider(
            body, 2, "Threshold (IQR multiplier / z-score)", 0.5, 5.0,
            float(config["outliers"]["threshold"]),
            lambda v: self._set_nested("outliers", "threshold", round(float(v), 2)),
        )
        row += 1

        # ------------------------------------------- dimensionality / select
        section = CollapsibleSection(self._builder, "Feature selection & dimensionality")
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._selection = self._labelled_menu(
            body, 0, "Feature selection", list(pp.FEATURE_SELECTION.values()),
            pp.FEATURE_SELECTION[config["feature_selection"]["method"]],
            lambda v: self._set_nested("feature_selection", "method", _key_for(pp.FEATURE_SELECTION, v)),
        )
        self._selection_k = self._labelled_slider(
            body, 1, "Keep top k features", 2, 100, float(config["feature_selection"]["k"]),
            lambda v: self._set_nested("feature_selection", "k", int(float(v))), integer=True,
        )
        self._dimensionality = self._labelled_menu(
            body, 2, "Dimensionality reduction", list(pp.DIM_REDUCTION.values()),
            pp.DIM_REDUCTION[config["dimensionality"]["method"]],
            lambda v: self._set_nested("dimensionality", "method", _key_for(pp.DIM_REDUCTION, v)),
        )
        self._components = self._labelled_slider(
            body, 3, "Components", 1, 50, float(config["dimensionality"]["n_components"]),
            lambda v: self._set_nested("dimensionality", "n_components", int(float(v))), integer=True,
        )
        row += 1

        # ------------------------------------------------------- imbalance
        section = CollapsibleSection(self._builder, "Class imbalance")
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        available = dict(pp.IMBALANCE_METHODS)
        if not optional.has("imblearn"):
            available = {k: (v if k in {"none", "class_weight"} else f"{v}  (needs imbalanced-learn)")
                         for k, v in available.items()}
        self._imbalance = self._labelled_menu(
            body, 0, "Resampling", list(available.values()),
            available[config["imbalance"]["method"]],
            lambda v: self._set_nested("imbalance", "method", _key_for(available, v)),
        )
        self._imbalance_k = self._labelled_slider(
            body, 1, "SMOTE neighbours (k)", 1, 15, float(config["imbalance"]["k_neighbors"]),
            lambda v: self._set_nested("imbalance", "k_neighbors", int(float(v))), integer=True,
        )
        info_banner(
            body, "Resampling runs inside the pipeline, so it only ever touches the training fold - "
                  "the test set keeps its real class balance.", kind="ok", wraplength=520,
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0), ipady=6, ipadx=8)
        row += 1

        # ------------------------------------------------------------ text
        section = CollapsibleSection(self._builder, "Text features")
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._text_column = self._labelled_menu(
            body, 0, "Text column", ["(none)"], "(none)", self._on_text_column,
        )
        self._text_method = self._labelled_menu(
            body, 1, "Vectoriser", ["TF-IDF", "Bag of words (counts)", "Hashing"],
            "TF-IDF",
            lambda v: self._set_nested("text", "method",
                                       {"TF-IDF": "tfidf", "Bag of words (counts)": "count",
                                        "Hashing": "hashing"}[v]),
        )
        self._text_features = self._labelled_slider(
            body, 2, "Max features", 100, 20000, float(config["text"]["max_features"]),
            lambda v: self._set_nested("text", "max_features", int(float(v))), integer=True,
        )
        self._text_ngram = self._labelled_slider(
            body, 3, "Max n-gram size", 1, 4, float(config["text"]["ngram_max"]),
            lambda v: self._set_nested("text", "ngram_max", int(float(v))), integer=True,
        )
        row += 1

        # ------------------------------------------------------ time series
        section = CollapsibleSection(self._builder, "Time-series features")
        section.grid(row=row, column=0, sticky="ew", pady=4)
        body = section.body
        self._ts_enabled = ctk.CTkSwitch(
            body, text="Build lag and rolling features (regression only)",
            command=self._on_ts_toggle, font=ctk.CTkFont(size=11),
        )
        self._ts_enabled.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self._ts_lags = self._labelled_entry(
            body, 1, "Lags (comma separated)", ",".join(str(l) for l in config["timeseries"]["lags"]),
            lambda v: self._set_nested("timeseries", "lags", _parse_ints(v, [1, 2, 3])),
        )
        self._ts_rolling = self._labelled_entry(
            body, 2, "Rolling windows", ",".join(str(w) for w in config["timeseries"]["rolling"]),
            lambda v: self._set_nested("timeseries", "rolling", _parse_ints(v, [])),
        )
        self._ts_difference = self._labelled_slider(
            body, 3, "Differencing order", 0, 2, float(config["timeseries"]["difference"]),
            lambda v: self._set_nested("timeseries", "difference", int(float(v))), integer=True,
        )
        info_banner(
            body, "Only past values become features. Same-timestamp columns are excluded, because "
                  "using them is leakage rather than forecasting.", kind="warn", wraplength=520,
        ).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0), ipady=6, ipadx=8)
        row += 1

        actions = ctk.CTkFrame(self._builder, fg_color="transparent")
        actions.grid(row=row, column=0, sticky="ew", pady=(10, 4))
        ctk.CTkButton(actions, text="Reset to defaults", width=140,
                      fg_color=("gray70", "gray30"), command=self.reset).pack(side="left")
        ctk.CTkButton(actions, text="Apply recommended", width=160,
                      command=self.apply_recommended).pack(side="left", padx=6)

    # -------------------------------------------------------- widget helpers
    def _labelled_menu(self, parent, row, label, values, initial, command, width=250):
        ctk.CTkLabel(parent, text=label, anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 8))
        menu = option_menu(parent, values, initial=initial,
                           command=lambda v: (command(v), self._changed()), width=width)
        menu.grid(row=row, column=1, sticky="e", pady=4)
        parent.grid_columnconfigure(0, weight=1)
        return menu

    def _labelled_slider(self, parent, row, label, low, high, initial, command, *, integer=False):
        holder = ctk.CTkFrame(parent, fg_color="transparent")
        holder.grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)
        holder.grid_columnconfigure(1, weight=1)

        caption = ctk.CTkLabel(holder, text=f"{label}: {_fmt(initial, integer)}", anchor="w",
                               font=ctk.CTkFont(size=11, weight="bold"))
        caption.grid(row=0, column=0, columnspan=2, sticky="w")

        steps = int(high - low) if integer else 100
        slider = ctk.CTkSlider(holder, from_=low, to=high, number_of_steps=max(steps, 1))
        slider.set(initial)
        slider.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        def on_change(value: float) -> None:
            caption.configure(text=f"{label}: {_fmt(value, integer)}")
            command(value)
            self._changed()

        slider.configure(command=on_change)
        return slider

    def _labelled_entry(self, parent, row, label, initial, command):
        ctk.CTkLabel(parent, text=label, anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 8))
        entry = ctk.CTkEntry(parent, width=200)
        entry.insert(0, initial)
        entry.grid(row=row, column=1, sticky="e", pady=4)

        def commit(_event=None) -> None:
            command(entry.get())
            self._changed()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        return entry

    # --------------------------------------------------------------- setters
    def _set(self, key: str, value: Any) -> None:
        self.state.preprocessing[key] = value

    def _set_nested(self, group: str, key: str, value: Any) -> None:
        self.state.preprocessing.setdefault(group, {})[key] = value

    def _on_poly(self, value: str) -> None:
        mapping = {
            "Off": (1, False),
            "Degree 2": (2, False),
            "Degree 3": (3, False),
            "Degree 2 (interactions only)": (2, True),
        }
        degree, interactions = mapping.get(value, (1, False))
        self._set("polynomial_degree", degree)
        self._set("polynomial_interaction_only", interactions)

    def _on_text_column(self, value: str) -> None:
        self._set_nested("text", "column", None if value == "(none)" else value)

    def _on_ts_toggle(self) -> None:
        self._set_nested("timeseries", "enabled", bool(self._ts_enabled.get()))
        self._changed()

    def _changed(self) -> None:
        self.state.dirty = True
        self._render_summary()
        self.bus.publish(PREPROCESSING_CHANGED, config=self.state.preprocessing)

    # ---------------------------------------------------------------- render
    def on_show(self) -> None:
        dataset = self.state.dataset
        config = self.state.preprocessing

        if dataset is not None:
            self._rebuild_column_switches()
            text_columns = ["(none)"] + [
                c for c in dataset.feature_columns()
                if dataset.feature_types.get(c) in {"text", "categorical"}
            ]
            self._text_column.configure(values=text_columns)
            current = config.get("text", {}).get("column")
            self._text_column.set(current if current in text_columns else "(none)")

            if config.get("timeseries", {}).get("enabled"):
                self._ts_enabled.select()
            else:
                self._ts_enabled.deselect()

        self._render_summary()

    def _rebuild_column_switches(self) -> None:
        for child in self._columns_holder.winfo_children():
            child.destroy()
        self._column_switches.clear()

        dataset = self.state.dataset
        if dataset is None:
            return
        dropped = set(self.state.preprocessing.get("drop_columns", []))

        columns = [c for c in dataset.feature_columns() if c != "__path__"]
        if len(columns) > 120:
            ctk.CTkLabel(
                self._columns_holder,
                text=f"{len(columns)} feature columns - too many to list individually.\n"
                     "Use feature selection below instead.",
                justify="left", font=ctk.CTkFont(size=11), text_color=("gray45", "gray60"),
            ).grid(row=0, column=0, columnspan=3, sticky="w", pady=6)
            return

        for index, column in enumerate(columns):
            kind = dataset.feature_types.get(column, "?")
            box = ctk.CTkCheckBox(
                self._columns_holder, text=f"{column}  ({kind[:4]})",
                font=ctk.CTkFont(size=11),
                command=lambda c=column: self._toggle_column(c),
            )
            box.grid(row=index // 3, column=index % 3, sticky="w", padx=4, pady=2)
            if column not in dropped:
                box.select()
            self._column_switches[column] = box

    def _toggle_column(self, column: str) -> None:
        dropped = set(self.state.preprocessing.get("drop_columns", []))
        if self._column_switches[column].get():
            dropped.discard(column)
        else:
            dropped.add(column)
        self.state.preprocessing["drop_columns"] = sorted(dropped)
        self._changed()

    def _render_summary(self) -> None:
        lines = pp.describe_pipeline(self.state.preprocessing, self.state.dataset)
        self._summary_box.configure(state="normal")
        self._summary_box.delete("1.0", "end")
        for index, line in enumerate(lines, start=1):
            self._summary_box.insert("end", f"{index}. {line}\n")
        self._summary_box.configure(state="disabled")

    # -------------------------------------------------------------- preview
    def run_preview(self) -> None:
        if not self.require_dataset():
            return
        dataset = self.state.dataset
        assert dataset is not None

        try:
            frame, log = pp.apply_frame_level_steps(
                dataset.frame, self.state.preprocessing,
                target=dataset.target, feature_types=dataset.feature_types,
            )
            sample = frame.head(400)
            features = [c for c in sample.columns if c != dataset.target]
            preprocessor = pp.build_preprocessor(
                dataset, self.state.preprocessing, task=self.state.task, feature_columns=features,
            )
            y = sample[dataset.target] if dataset.target and dataset.target in sample.columns else None
            transformed = preprocessor.fit_transform(sample[features], y)
        except Exception as exc:
            self.show_error("Preview failed", exc)
            self._preview_note.configure(text="")
            return

        import numpy as np
        import pandas as pd

        array = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        names = pp.get_feature_names(preprocessor, fallback=array.shape[1])
        show = array[:, :40]
        preview = pd.DataFrame(show, columns=[str(n)[:22] for n in names[: show.shape[1]]]).round(4)
        self._preview_table.set_dataframe(preview.head(50))

        note = (
            f"{len(features)} input columns -> {array.shape[1]} features. "
            f"Showing {min(40, array.shape[1])} of them for the first 50 rows."
        )
        if log:
            note += "\n" + " | ".join(log)
        self._preview_note.configure(text=note)
        self.status(f"Preview: {len(features)} columns expanded to {array.shape[1]} features")

    # -------------------------------------------------------------- actions
    def reset(self) -> None:
        from utils.state import default_preprocessing

        if not messagebox.askyesno("Reset preprocessing",
                                   "Restore every preprocessing option to its default?"):
            return
        self.state.preprocessing = default_preprocessing(self.state.settings)
        for child in self._builder.winfo_children():
            child.destroy()
        self._build_sections()
        self.on_show()
        self.status("Preprocessing reset to defaults")

    def apply_recommended(self) -> None:
        if not self.require_dataset():
            return
        from dataio.profiler import profile_dataset
        from training.automl import recommend_pipeline

        profile = profile_dataset(self.state.dataset)
        recommendations = recommend_pipeline(profile, self.state.task, top_k=1)
        if not recommendations:
            messagebox.showinfo("No recommendation",
                                "No suitable model is available for this task.")
            return

        best = recommendations[0]
        for key, value in best.preprocessing.items():
            if isinstance(value, dict) and isinstance(self.state.preprocessing.get(key), dict):
                self.state.preprocessing[key].update(value)
            else:
                self.state.preprocessing[key] = value

        for child in self._builder.winfo_children():
            child.destroy()
        self._build_sections()
        self.on_show()
        self._changed()
        messagebox.showinfo(
            "Recommended preprocessing applied",
            f"Tuned for {best.model_label}:\n\n" + "\n".join(f"- {r}" for r in best.rationale),
        )

    def refresh_theme(self) -> None:
        self._preview_table.refresh_theme()


def _key_for(mapping: dict[str, str], label: str) -> str:
    for key, value in mapping.items():
        if value == label:
            return key
    return next(iter(mapping))


def _fmt(value: float, integer: bool) -> str:
    return str(int(round(float(value)))) if integer else f"{float(value):.2f}"


def _parse_ints(text: str, fallback: list[int]) -> list[int]:
    values = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if part:
            try:
                values.append(int(float(part)))
            except ValueError:
                continue
    return values or fallback
