"""Data page: load files, preview rows, inspect statistics, choose the target."""

from __future__ import annotations

import threading
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any

import customtkinter as ctk
import pandas as pd

from dataio import loaders
from dataio.profiler import (
    DataProfile,
    correlation_matrix,
    missing_value_summary,
    profile_dataset,
    suggest_preprocessing,
)
from evaluation import plots
from ui.pages.base import Page
from ui.widgets import Card, DataTable, PlotFrame, StatBadge, bullet_list, info_banner, option_menu
from utils.events import DATASET_LOADED, PROJECT_LOADED, TARGET_CHANGED

TASK_LABELS = {
    "classification": "Classification (predict a category)",
    "regression": "Regression (predict a number)",
    "clustering": "Clustering (find groups, no target)",
}


class DataPage(Page):
    title = "Data"
    subtitle = "Load a dataset, review its shape and quality, then choose what to predict."

    def build(self) -> None:
        # The toolbar row must not absorb spare height - only the tabs grow.
        self.content.grid_rowconfigure(0, weight=0)
        self.content.grid_rowconfigure(1, weight=1)

        self._build_toolbar()
        self._build_body()

        self.bus.subscribe(DATASET_LOADED, lambda **_: self.on_show())
        self.bus.subscribe(PROJECT_LOADED, lambda **_: self.on_show())

    # ----------------------------------------------------------------- layout
    def _build_toolbar(self) -> None:
        bar = ctk.CTkFrame(self.content, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        ctk.CTkButton(bar, text="Load file...", width=120, command=self.load_file).pack(side="left")
        ctk.CTkButton(bar, text="Load image folder...", width=160,
                      command=self.load_images).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Load raster / satellite...", width=185,
                      command=self.load_raster).pack(side="left", padx=(0, 6))
        ctk.CTkButton(bar, text="Load scenario...", width=140, fg_color=("gray70", "gray30"),
                      hover_color=("gray60", "gray40"),
                      command=lambda: self.navigate("scenarios")).pack(side="left")

        self._file_label = ctk.CTkLabel(
            bar, text="No dataset loaded", anchor="e", font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray60"),
        )
        self._file_label.pack(side="right", padx=6)

    def _build_body(self) -> None:
        self._tabs = ctk.CTkTabview(self.content)
        self._tabs.grid(row=1, column=0, sticky="nsew")
        for name in ("Preview", "Statistics", "Charts", "Quality"):
            self._tabs.add(name)
            self._tabs.tab(name).grid_columnconfigure(0, weight=1)
            self._tabs.tab(name).grid_rowconfigure(0, weight=1)

        self._build_preview_tab(self._tabs.tab("Preview"))
        self._build_stats_tab(self._tabs.tab("Statistics"))
        self._build_charts_tab(self._tabs.tab("Charts"))
        self._build_quality_tab(self._tabs.tab("Quality"))

    def _build_preview_tab(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", pady=(6, 6), padx=6)
        top.grid_columnconfigure(6, weight=1)

        self._badges = {}
        for index, key in enumerate(("Rows", "Columns", "Missing", "Duplicates", "Memory")):
            badge = StatBadge(top, key)
            badge.grid(row=0, column=index, padx=(0, 8), sticky="w")
            self._badges[key] = badge

        selectors = ctk.CTkFrame(top, fg_color="transparent")
        selectors.grid(row=0, column=6, sticky="e")

        ctk.CTkLabel(selectors, text="Target column", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 6))
        self._target_menu = option_menu(selectors, ["-"], command=self._on_target_change, width=190)
        self._target_menu.grid(row=1, column=0, padx=(0, 10))

        ctk.CTkLabel(selectors, text="Task", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=1, sticky="w")
        self._task_menu = option_menu(
            selectors, list(TASK_LABELS.values()), command=self._on_task_change, width=260,
        )
        self._task_menu.grid(row=1, column=1)

        self._preview_table = DataTable(parent, height=18)
        self._preview_table.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self._preview_note = ctk.CTkLabel(
            parent, text="", anchor="w", font=ctk.CTkFont(size=10), text_color=("gray45", "gray60"),
        )
        self._preview_note.grid(row=2, column=0, sticky="w", padx=8, pady=(0, 6))

    def _build_stats_tab(self, parent: Any) -> None:
        parent.grid_rowconfigure(0, weight=1)
        self._stats_table = DataTable(parent, height=20)
        self._stats_table.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

    def _build_charts_tab(self, parent: Any) -> None:
        parent.grid_rowconfigure(1, weight=1)

        controls = ctk.CTkFrame(parent, fg_color="transparent")
        controls.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 0))

        ctk.CTkLabel(controls, text="Chart", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._chart_menu = option_menu(
            controls,
            ["Target distribution", "Column distribution", "Correlation matrix", "Missing values"],
            command=lambda _v: self._draw_chart(), width=200,
        )
        self._chart_menu.pack(side="left", padx=8)

        ctk.CTkLabel(controls, text="Column", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        self._column_menu = option_menu(controls, ["-"], command=lambda _v: self._draw_chart(), width=200)
        self._column_menu.pack(side="left", padx=8)

        self._chart = PlotFrame(parent, placeholder="Load a dataset to see its charts.")
        self._chart.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)

    def _build_quality_tab(self, parent: Any) -> None:
        parent.grid_rowconfigure(0, weight=1)
        self._quality_scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        self._quality_scroll.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._quality_scroll.grid_columnconfigure(0, weight=1)

    # ------------------------------------------------------------------ loads
    def load_file(self) -> None:
        path = filedialog.askopenfilename(title="Load dataset", filetypes=loaders.FILE_TYPES)
        if not path:
            return
        self._load(lambda: loaders.load_any(path), Path(path).name)

    def load_images(self) -> None:
        folder = filedialog.askdirectory(title="Select a folder with one sub-folder per class")
        if not folder:
            return
        dialog = _ImageOptionsDialog(self)
        self.wait_window(dialog)
        if dialog.result is None:
            return
        size, grayscale, limit = dialog.result
        self._load(
            lambda: loaders.load_image_folder(
                folder, size=size, grayscale=grayscale, max_per_class=limit
            ),
            Path(folder).name,
            slow=True,
        )

    def load_raster(self) -> None:
        """Load a GeoTIFF scene as a pixel table, or a folder of raster patches."""
        from utils import optional

        if not (optional.has("rasterio") or optional.has("tifffile")):
            messagebox.showwarning(
                "Raster support unavailable",
                "Reading multi-band satellite rasters needs rasterio.\n\n"
                "Install with:  pip install rasterio",
            )
            return

        dialog = _RasterOptionsDialog(self)
        self.wait_window(dialog)
        if dialog.result is None:
            return
        options = dialog.result

        from dataio.raster import load_raster_pixels, load_raster_tiles

        if options["mode"] == "pixels":
            path = options["path"]
            self._load(
                lambda: load_raster_pixels(
                    path,
                    label_path=options["label_path"] or None,
                    band_map=options["band_map"],
                    indices=options["indices"],
                    max_pixels=options["max_pixels"],
                    include_coordinates=options["coordinates"],
                ),
                Path(path).name,
                slow=True,
            )
        else:
            root = options["path"]
            self._load(
                lambda: load_raster_tiles(
                    root,
                    size=options["size"],
                    band_map=options["band_map"],
                    indices=options["indices"],
                    reduce_to_stats=options["stats"],
                ),
                Path(root).name,
                slow=True,
            )

    def _load(self, loader, label: str, *, slow: bool = False) -> None:
        """Run a loader, off the UI thread when it may take a while."""
        self.status(f"Loading {label}...")

        if not slow:
            try:
                dataset = loader()
            except Exception as exc:
                self.show_error("Could not load the data", exc)
                return
            self._accept(dataset, label)
            return

        progress = ctk.CTkToplevel(self)
        progress.title("Loading")
        progress.geometry("340x110")
        progress.transient(self.winfo_toplevel())
        progress.grab_set()
        ctk.CTkLabel(progress, text=f"Reading {label}...\nThis can take a moment for large folders.",
                     justify="center").pack(pady=14)
        bar = ctk.CTkProgressBar(progress, width=280, mode="indeterminate")
        bar.pack(pady=6)
        bar.start()

        result: dict[str, Any] = {}

        def work() -> None:
            try:
                result["dataset"] = loader()
            except Exception as exc:
                result["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def poll() -> None:
            if thread.is_alive():
                self.after(120, poll)
                return
            bar.stop()
            progress.grab_release()
            progress.destroy()
            if "error" in result:
                self.show_error("Could not load the data", result["error"])
            else:
                self._accept(result["dataset"], label)

        self.after(120, poll)

    def _accept(self, dataset, label: str) -> None:
        self.state.set_dataset(dataset)
        self.state.task = self.state.infer_task()
        self.status(f"Loaded {label}: {dataset.shape_label}")
        self.on_show()

    # ----------------------------------------------------------------- render
    def on_show(self) -> None:
        dataset = self.state.dataset
        if dataset is None:
            self._file_label.configure(text="No dataset loaded")
            self._preview_table.clear()
            self._stats_table.clear()
            self._chart.clear()
            for badge in self._badges.values():
                badge.set("-")
            self._target_menu.configure(values=["-"])
            self._target_menu.set("-")
            return

        source = Path(dataset.source_path).name if dataset.source_path else dataset.kind
        self._file_label.configure(text=f"{dataset.name}  ({source})  {dataset.shape_label}")

        profile = profile_dataset(dataset)
        self._profile = profile

        self._badges["Rows"].set(f"{profile.n_rows:,}")
        self._badges["Columns"].set(str(profile.n_cols))
        self._badges["Missing"].set(
            f"{profile.total_missing:,}",
            colour=("#C0392B", "#E77E6B") if profile.total_missing else None,
        )
        self._badges["Duplicates"].set(f"{profile.duplicate_rows:,}")
        self._badges["Memory"].set(f"{profile.memory_bytes / 1024 / 1024:.1f} MB")

        columns = ["(none - clustering)"] + [str(c) for c in dataset.frame.columns]
        self._target_menu.configure(values=columns)
        self._target_menu.set(str(dataset.target) if dataset.target else columns[0])
        self._task_menu.set(TASK_LABELS.get(self.state.task, TASK_LABELS["classification"]))

        preview_rows = self.state.settings.preview_rows
        display = dataset.frame.head(preview_rows)
        if "__path__" in display.columns:
            display = display.drop(columns="__path__")
        if display.shape[1] > 60:
            display = display.iloc[:, :60]
            self._preview_note.configure(
                text=f"Showing the first {min(preview_rows, profile.n_rows):,} rows and 60 of "
                     f"{profile.n_cols} columns. Full statistics are on the Statistics tab.")
        else:
            self._preview_note.configure(
                text=f"Showing the first {min(preview_rows, profile.n_rows):,} of {profile.n_rows:,} rows. "
                     f"Click a column header to sort.")
        self._preview_table.set_dataframe(display)

        self._stats_table.set_rows([c.as_row() for c in profile.columns])

        numeric = [c.name for c in profile.columns if c.inferred == "numeric"]
        self._column_menu.configure(values=numeric or ["-"])
        if numeric:
            self._column_menu.set(numeric[0])
        self._draw_chart()
        self._render_quality(profile)

    def _draw_chart(self) -> None:
        dataset = self.state.dataset
        if dataset is None:
            return
        choice = self._chart_menu.get()
        frame = dataset.frame

        if choice == "Target distribution":
            if not dataset.target or dataset.target not in frame.columns:
                self._chart.show_message("No target column selected.")
                return
            series = frame[dataset.target]
            from dataio.profiler import class_distribution

            distribution = class_distribution(series)
            if distribution:
                self._chart.show(lambda: plots.class_distribution(distribution))
            else:
                self._chart.show(lambda: plots.distribution_plot(series, str(dataset.target)))

        elif choice == "Column distribution":
            column = self._column_menu.get()
            if column in frame.columns:
                self._chart.show(lambda: plots.distribution_plot(frame[column], column))
            else:
                self._chart.show_message("Select a numeric column.")

        elif choice == "Correlation matrix":
            matrix = correlation_matrix(frame)
            self._chart.show(lambda: plots.correlation_heatmap(matrix))

        else:
            summary = missing_value_summary(frame)
            self._chart.show(lambda: plots.missing_values_plot(summary))

    def _render_quality(self, profile: DataProfile) -> None:
        for child in self._quality_scroll.winfo_children():
            child.destroy()

        row = 0
        tips = suggest_preprocessing(profile)
        card = Card(self._quality_scroll, "Recommendations",
                    "Generated from this dataset's shape, missingness and balance.")
        card.grid(row=row, column=0, sticky="ew", pady=(0, 10))
        bullet_list(card.body, tips).grid(row=0, column=0, sticky="ew")
        row += 1

        if profile.class_distribution:
            balance = Card(self._quality_scroll, "Class balance")
            balance.grid(row=row, column=0, sticky="ew", pady=(0, 10))
            total = sum(profile.class_distribution.values())
            lines = [
                f"{label}: {count:,} ({100 * count / total:.1f}%)"
                for label, count in profile.class_distribution.items()
            ]
            bullet_list(balance.body, lines).grid(row=0, column=0, sticky="w")
            if profile.is_imbalanced:
                info_banner(
                    balance.body,
                    f"Imbalance ratio {profile.imbalance_ratio:.1f}:1. Accuracy will be misleading - "
                    "use F1 or PR-AUC, and consider SMOTE or class weights on the Preprocessing page.",
                    kind="warn",
                ).grid(row=1, column=0, sticky="ew", pady=(8, 0), ipady=6, ipadx=8)
            row += 1

        missing = missing_value_summary(profile_frame(self.state))
        if not missing.empty:
            card = Card(self._quality_scroll, "Missing values by column")
            card.grid(row=row, column=0, sticky="ew", pady=(0, 10))
            table = DataTable(card.body, height=min(10, len(missing)))
            table.grid(row=0, column=0, sticky="ew")
            table.set_dataframe(missing.assign(percent=missing["percent"].round(2)))
            row += 1

        types = Card(self._quality_scroll, "Detected column types",
                     "Change a type by editing the source file; the studio re-infers on load.")
        types.grid(row=row, column=0, sticky="ew", pady=(0, 10))
        grouped: dict[str, list[str]] = {}
        for column in profile.columns:
            grouped.setdefault(column.inferred, []).append(column.name)
        lines = [
            f"{kind} ({len(names)}): " + ", ".join(names[:12]) + (" ..." if len(names) > 12 else "")
            for kind, names in sorted(grouped.items())
        ]
        bullet_list(types.body, lines).grid(row=0, column=0, sticky="w")

    # ---------------------------------------------------------------- events
    def _on_target_change(self, value: str) -> None:
        if self.state.dataset is None:
            return
        target = None if value.startswith("(none") else value
        self.state.set_target(target)
        self.state.task = self.state.infer_task()
        self._task_menu.set(TASK_LABELS.get(self.state.task, TASK_LABELS["classification"]))
        self.status(f"Target set to '{target}' - task inferred as {self.state.task}"
                    if target else "No target: switched to clustering")
        self.on_show()

    def _on_task_change(self, label: str) -> None:
        for key, text in TASK_LABELS.items():
            if text == label:
                self.state.task = key
                break
        self.bus.publish(TARGET_CHANGED, target=self.state.dataset.target if self.state.dataset else None)
        self.status(f"Task set to {self.state.task}")

    def refresh_theme(self) -> None:
        self._preview_table.refresh_theme()
        self._stats_table.refresh_theme()
        self._chart.refresh()


def profile_frame(state) -> pd.DataFrame:
    return state.dataset.frame if state.dataset is not None else pd.DataFrame()


class _ImageOptionsDialog(ctk.CTkToplevel):
    """Ask how to resize and sample an image folder before loading it."""

    def __init__(self, master: Any) -> None:
        super().__init__(master)
        self.title("Image loading options")
        self.geometry("400x290")
        self.transient(master.winfo_toplevel())
        self.grab_set()
        self.result: tuple[int, bool, int | None] | None = None

        ctk.CTkLabel(self, text="Image import", font=ctk.CTkFont(size=15, weight="bold")).pack(pady=(14, 4))
        ctk.CTkLabel(
            self, text="Every image is resized to a square and flattened into pixel columns.",
            wraplength=350, font=ctk.CTkFont(size=11), text_color=("gray40", "gray60"),
        ).pack(pady=(0, 10))

        ctk.CTkLabel(self, text="Resize to (pixels per side)").pack()
        self._size = ctk.CTkOptionMenu(self, values=["28", "32", "48", "64", "96", "128"])
        self._size.set("64")
        self._size.pack(pady=(2, 8))

        self._grayscale = ctk.CTkSwitch(self, text="Convert to grayscale (3x fewer features)")
        self._grayscale.select()
        self._grayscale.pack(pady=4)

        ctk.CTkLabel(self, text="Max images per class (0 = all)").pack(pady=(8, 0))
        self._limit = ctk.CTkEntry(self, width=120, justify="center")
        self._limit.insert(0, "0")
        self._limit.pack(pady=(2, 10))

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(pady=6)
        ctk.CTkButton(buttons, text="Load", width=100, command=self._accept).pack(side="left", padx=5)
        ctk.CTkButton(buttons, text="Cancel", width=100, fg_color=("gray70", "gray30"),
                      command=self.destroy).pack(side="left", padx=5)

    def _accept(self) -> None:
        try:
            limit = int(self._limit.get() or 0)
        except ValueError:
            limit = 0
        self.result = (int(self._size.get()), bool(self._grayscale.get()), limit or None)
        self.destroy()


class _RasterOptionsDialog(ctk.CTkToplevel):
    """Configure how a satellite raster is turned into a training table."""

    def __init__(self, master: Any) -> None:
        super().__init__(master)
        self.title("Load raster / satellite data")
        self.geometry("620x740")
        self.transient(master.winfo_toplevel())
        self.grab_set()
        self.result: dict[str, Any] | None = None
        self._info = None

        from dataio.raster import BAND_PRESETS, SPECTRAL_INDICES

        self._presets = BAND_PRESETS
        self._all_indices = SPECTRAL_INDICES

        frame = ctk.CTkScrollableFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=12, pady=(12, 4))

        ctk.CTkLabel(frame, text="Satellite / multi-band raster",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(
            frame,
            text="Multi-band GeoTIFFs are read with every band intact, honouring nodata and "
                 "the coordinate system. Pillow would keep only the first band.",
            wraplength=560, justify="left", font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray60"),
        ).pack(anchor="w", pady=(2, 12))

        # -- mode ----------------------------------------------------------
        ctk.CTkLabel(frame, text="What are you training on?",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w")
        self._mode = ctk.StringVar(value="pixels")
        ctk.CTkRadioButton(
            frame, text="One scene -> classify every pixel (land cover)",
            variable=self._mode, value="pixels", command=self._sync,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=2)
        ctk.CTkRadioButton(
            frame, text="Folder of labelled patches -> classify each patch (scene type)",
            variable=self._mode, value="tiles", command=self._sync,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=2)

        # -- paths ---------------------------------------------------------
        self._path_label = ctk.CTkLabel(frame, text="Scene raster", anchor="w",
                                        font=ctk.CTkFont(size=12, weight="bold"))
        self._path_label.pack(anchor="w", pady=(12, 2))
        row = ctk.CTkFrame(frame, fg_color="transparent")
        row.pack(fill="x")
        self._path = ctk.CTkEntry(row, placeholder_text="select a .tif scene or a folder")
        self._path.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Browse", width=80, command=self._browse).pack(side="left", padx=6)

        self._meta = ctk.CTkLabel(frame, text="", anchor="w", justify="left", wraplength=560,
                                  font=ctk.CTkFont(family="Consolas", size=10),
                                  text_color=("gray40", "gray60"))
        self._meta.pack(anchor="w", pady=(4, 0))

        self._label_caption = ctk.CTkLabel(frame, text="Label raster (optional, same footprint)",
                                           anchor="w", font=ctk.CTkFont(size=12, weight="bold"))
        self._label_caption.pack(anchor="w", pady=(12, 2))
        row = ctk.CTkFrame(frame, fg_color="transparent")
        row.pack(fill="x")
        self._label_path = ctk.CTkEntry(row, placeholder_text="classified raster giving each pixel's class")
        self._label_path.pack(side="left", fill="x", expand=True)
        self._label_browse = ctk.CTkButton(row, text="Browse", width=80,
                                           command=self._browse_labels)
        self._label_browse.pack(side="left", padx=6)
        self._label_row = row

        # -- bands ---------------------------------------------------------
        # Kept as an attribute: _sync re-packs the label widgets *before* this
        # header, since pack() otherwise appends them to the end of the frame.
        self._band_header = ctk.CTkLabel(frame, text="Band layout", anchor="w",
                                         font=ctk.CTkFont(size=12, weight="bold"))
        self._band_header.pack(anchor="w", pady=(12, 2))
        ctk.CTkLabel(frame, text="Naming the bands lets the studio compute spectral indices.",
                     anchor="w", font=ctk.CTkFont(size=10),
                     text_color=("gray45", "gray60")).pack(anchor="w")
        self._preset = ctk.CTkOptionMenu(frame, values=list(self._presets),
                                         command=lambda _v: self._sync_indices())
        self._preset.set("Sentinel-2 (6 band)")
        self._preset.pack(fill="x", pady=(2, 4))

        ctk.CTkLabel(frame, text="Spectral indices", anchor="w",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", pady=(12, 2))
        self._index_holder = ctk.CTkFrame(frame, fg_color="transparent")
        self._index_holder.pack(fill="x")
        self._index_boxes: dict[str, ctk.CTkCheckBox] = {}

        # -- sampling ------------------------------------------------------
        self._pixels_caption = ctk.CTkLabel(frame, text="Maximum pixels: 200,000", anchor="w",
                                            font=ctk.CTkFont(size=12, weight="bold"))
        self._pixels_caption.pack(anchor="w", pady=(12, 2))
        self._max_pixels = ctk.CTkSlider(
            frame, from_=10_000, to=1_000_000, number_of_steps=99,
            command=lambda v: self._pixels_caption.configure(
                text=f"Maximum pixels: {int(round(float(v))):,}"),
        )
        self._max_pixels.set(200_000)
        self._max_pixels.pack(fill="x", pady=2)
        self._pixels_hint = ctk.CTkLabel(
            frame, text="A full scene can hold tens of millions of pixels; a random sample "
                        "trains just as well and far faster.",
            anchor="w", justify="left", wraplength=560, font=ctk.CTkFont(size=10),
            text_color=("gray45", "gray60"),
        )
        self._pixels_hint.pack(anchor="w")

        self._coordinates = ctk.CTkSwitch(frame, text="Include pixel row/column and map coordinates",
                                          font=ctk.CTkFont(size=11))
        self._coordinates.pack(anchor="w", pady=(10, 2))

        self._tile_caption = ctk.CTkLabel(frame, text="Patch resize: 32 px", anchor="w",
                                          font=ctk.CTkFont(size=12, weight="bold"))
        self._tile_size = ctk.CTkSlider(frame, from_=8, to=96, number_of_steps=11,
                                        command=lambda v: self._tile_caption.configure(
                                            text=f"Patch resize: {int(round(float(v)))} px"))
        self._tile_size.set(32)
        self._stats = ctk.CTkSwitch(
            frame, text="Summarise each patch to per-band statistics (recommended)",
            font=ctk.CTkFont(size=11),
        )
        self._stats.select()
        for widget in (self._tile_caption, self._tile_size, self._stats):
            widget.pack(anchor="w", fill="x", pady=2)

        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(fill="x", padx=12, pady=(4, 12))
        ctk.CTkButton(buttons, text="Load", width=110, command=self._accept).pack(side="right", padx=4)
        ctk.CTkButton(buttons, text="Cancel", width=100, fg_color=("gray70", "gray30"),
                      command=self.destroy).pack(side="right")

        self._sync_indices()
        self._sync()

    # ------------------------------------------------------------- helpers
    def _sync(self) -> None:
        pixel_mode = self._mode.get() == "pixels"
        self._path_label.configure(text="Scene raster" if pixel_mode else "Folder of class sub-folders")

        for widget in (self._label_caption, self._label_row):
            widget.pack_forget()
        if pixel_mode:
            # 'before' keeps these in place; a bare pack() would append them to
            # the bottom of the dialog, far from the scene path they belong to.
            self._label_caption.pack(anchor="w", pady=(12, 2), before=self._band_header)
            self._label_row.pack(fill="x", before=self._band_header)

        for widget in (self._pixels_caption, self._max_pixels,
                       self._pixels_hint, self._coordinates):
            if pixel_mode:
                widget.pack(anchor="w", fill="x", pady=2)
            else:
                widget.pack_forget()
        for widget in (self._tile_caption, self._tile_size, self._stats):
            if pixel_mode:
                widget.pack_forget()
            else:
                widget.pack(anchor="w", fill="x", pady=2)

    def _sync_indices(self) -> None:
        from dataio.raster import available_indices

        for child in self._index_holder.winfo_children():
            child.destroy()
        self._index_boxes.clear()

        band_map = self._presets.get(self._preset.get(), {})
        usable = available_indices(band_map)
        if not usable:
            ctk.CTkLabel(self._index_holder,
                         text="Choose a sensor preset above to enable spectral indices.",
                         anchor="w", font=ctk.CTkFont(size=10),
                         text_color=("gray45", "gray60")).pack(anchor="w")
            return

        for position, name in enumerate(usable):
            description = self._all_indices[name][0]
            box = ctk.CTkCheckBox(self._index_holder, text=f"{name.upper()} - {description}",
                                  font=ctk.CTkFont(size=11))
            if name in {"ndvi", "ndwi"}:
                box.select()
            box.grid(row=position, column=0, sticky="w", pady=1)
            self._index_boxes[name] = box

    def _browse(self) -> None:
        if self._mode.get() == "pixels":
            path = filedialog.askopenfilename(
                title="Select a raster scene",
                filetypes=[("Raster / GeoTIFF", "*.tif *.tiff *.img *.jp2 *.vrt"), ("All files", "*.*")],
            )
        else:
            path = filedialog.askdirectory(title="Select the folder holding your class sub-folders")
        if not path:
            return
        self._path.delete(0, "end")
        self._path.insert(0, path)
        self._describe(path)

    def _browse_labels(self) -> None:
        path = filedialog.askopenfilename(
            title="Select the label raster",
            filetypes=[("Raster / GeoTIFF", "*.tif *.tiff *.img"), ("All files", "*.*")],
        )
        if path:
            self._label_path.delete(0, "end")
            self._label_path.insert(0, path)

    def _describe(self, path: str) -> None:
        if self._mode.get() != "pixels":
            self._meta.configure(text="")
            return
        from dataio.raster import RasterError, describe_raster

        try:
            info = describe_raster(path)
        except RasterError as exc:
            self._meta.configure(text=str(exc))
            return
        self._info = info
        self._meta.configure(text="\n".join(info.summary_lines()))

        # Point the preset at whichever layout matches the band count.
        for name, mapping in self._presets.items():
            if mapping and len(mapping) == info.bands:
                self._preset.set(name)
                self._sync_indices()
                break

    def _accept(self) -> None:
        path = self._path.get().strip()
        if not path:
            messagebox.showinfo("No file selected", "Choose a raster scene or folder first.")
            return
        self.result = {
            "mode": self._mode.get(),
            "path": path,
            "label_path": self._label_path.get().strip(),
            "band_map": self._presets.get(self._preset.get(), {}),
            "indices": [name for name, box in self._index_boxes.items() if box.get()],
            "max_pixels": int(round(self._max_pixels.get())),
            "coordinates": bool(self._coordinates.get()),
            "size": int(round(self._tile_size.get())),
            "stats": bool(self._stats.get()),
        }
        self.destroy()
