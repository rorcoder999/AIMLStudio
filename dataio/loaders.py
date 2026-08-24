"""Multi-format dataset loaders.

Every loader returns a :class:`~utils.state.Dataset`, so the rest of the studio
never has to care whether the data arrived as a spreadsheet or a folder of JPEGs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from utils import optional
from utils.state import Dataset

TABULAR_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet", ".pq"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

FILE_TYPES = [
    ("All supported", "*.csv *.tsv *.xlsx *.xls *.json *.parquet *.pq"),
    ("CSV files", "*.csv *.tsv *.txt"),
    ("Excel files", "*.xlsx *.xls"),
    ("JSON files", "*.json"),
    ("Parquet files", "*.parquet *.pq"),
    ("All files", "*.*"),
]


class LoadError(Exception):
    """Raised with a user-facing message when a file cannot be read."""


def load_any(path: str | Path, **kwargs: Any) -> Dataset:
    """Dispatch to the right loader based on the path's suffix."""
    path = Path(path)
    if path.is_dir():
        return load_image_folder(path, **kwargs)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt"}:
        return load_csv(path, **kwargs)
    if suffix in {".xlsx", ".xls"}:
        return load_excel(path, **kwargs)
    if suffix == ".json":
        return load_json(path, **kwargs)
    if suffix in {".parquet", ".pq"}:
        return load_parquet(path, **kwargs)
    if suffix in RASTER_ONLY_SUFFIXES or (suffix in {".tif", ".tiff"} and _is_raster(path)):
        # Multi-band / 16-bit / georeferenced rasters go through the raster reader;
        # Pillow would drop every band but the first.
        from dataio.raster import RasterError, load_raster_pixels

        try:
            return load_raster_pixels(path, **kwargs)
        except RasterError as exc:
            raise LoadError(str(exc)) from exc
    if suffix in IMAGE_SUFFIXES:
        raise LoadError(
            "Select the folder that contains your class sub-folders, not a single image."
        )
    raise LoadError(f"Unsupported file type '{suffix}'.")


RASTER_ONLY_SUFFIXES = {".img", ".jp2", ".vrt", ".bsq", ".bil", ".bip"}


def _first_image(class_dirs: list[Path]) -> Path | None:
    """The first readable image file across the class folders, used to sniff format."""
    for class_dir in class_dirs:
        for candidate in sorted(class_dir.iterdir()):
            if candidate.suffix.lower() in IMAGE_SUFFIXES:
                return candidate
    return None


def _is_raster(path: Path) -> bool:
    """True when a .tif carries more than an ordinary 8-bit picture."""
    try:
        from dataio.raster import looks_like_satellite

        return looks_like_satellite(path)
    except Exception:
        return False


# --------------------------------------------------------------------- tabular
def load_csv(path: str | Path, *, separator: str | None = None, **_: Any) -> Dataset:
    path = Path(path)
    try:
        if separator:
            frame = pd.read_csv(path, sep=separator)
        else:
            # sep=None with the python engine sniffs the delimiter for us.
            frame = pd.read_csv(path, sep=None, engine="python")
    except UnicodeDecodeError:
        frame = pd.read_csv(path, sep=None, engine="python", encoding="latin-1")
    except Exception as exc:
        raise LoadError(f"Could not read CSV '{path.name}': {exc}") from exc
    return _finish(frame, path)


def load_excel(path: str | Path, *, sheet: str | int = 0, **_: Any) -> Dataset:
    path = Path(path)
    if not optional.has("openpyxl") and path.suffix.lower() == ".xlsx":
        raise LoadError(optional.missing_reason("openpyxl"))
    try:
        frame = pd.read_excel(path, sheet_name=sheet)
    except Exception as exc:
        raise LoadError(f"Could not read Excel '{path.name}': {exc}") from exc
    if isinstance(frame, dict):  # sheet_name=None returns every sheet
        frame = next(iter(frame.values()))
    return _finish(frame, path)


def excel_sheet_names(path: str | Path) -> list[str]:
    try:
        return list(pd.ExcelFile(path).sheet_names)
    except Exception:
        return []


def load_json(path: str | Path, **_: Any) -> Dataset:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        try:  # newline-delimited JSON
            frame = pd.read_json(path, lines=True)
            return _finish(frame, path)
        except Exception as exc:
            raise LoadError(f"Could not parse JSON '{path.name}': {exc}") from exc
    except OSError as exc:
        raise LoadError(f"Could not open '{path.name}': {exc}") from exc

    frame = _json_to_frame(raw)
    if frame is None:
        raise LoadError(
            "This JSON is not table-shaped. Provide a list of records or an object "
            "whose values are equal-length lists."
        )
    return _finish(frame, path)


def _json_to_frame(raw: Any) -> pd.DataFrame | None:
    if isinstance(raw, list):
        return pd.json_normalize(raw)
    if isinstance(raw, dict):
        # Common wrapper shapes: {"data": [...]} or {"records": [...]}.
        for key in ("data", "records", "rows", "items", "values"):
            if isinstance(raw.get(key), list):
                return pd.json_normalize(raw[key])
        if raw and all(isinstance(v, list) for v in raw.values()):
            lengths = {len(v) for v in raw.values()}
            if len(lengths) == 1:
                return pd.DataFrame(raw)
        return pd.json_normalize(raw)
    return None


def load_parquet(path: str | Path, **_: Any) -> Dataset:
    if not optional.has("pyarrow"):
        raise LoadError(optional.missing_reason("pyarrow"))
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise LoadError(f"Could not read Parquet '{Path(path).name}': {exc}") from exc
    return _finish(frame, Path(path))


# ----------------------------------------------------------------- time series
def load_timeseries(
    path: str | Path, *, datetime_column: str | None = None, **kwargs: Any
) -> Dataset:
    """Load a table and mark it as a time series, sorted by its timestamp column."""
    dataset = load_any(path, **kwargs)
    column = datetime_column or detect_datetime_column(dataset.frame)
    if column is None:
        raise LoadError(
            "No timestamp column found. Add a parseable date/time column, or pick "
            "one explicitly."
        )
    frame = dataset.frame.copy()
    frame[column] = pd.to_datetime(frame[column], errors="coerce")
    frame = frame.dropna(subset=[column]).sort_values(column).reset_index(drop=True)
    dataset.frame = frame
    dataset.kind = "timeseries"
    dataset.datetime_column = column
    dataset.feature_types = infer_feature_types(frame)
    return dataset


def detect_datetime_column(frame: pd.DataFrame) -> str | None:
    """First column that is already datetime, or that parses cleanly as one."""
    for column in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            return str(column)
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            continue
        sample = frame[column].dropna().head(50)
        if sample.empty:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce")
        except Exception:
            continue
        if parsed.notna().mean() > 0.9:
            return str(column)
    return None


# ---------------------------------------------------------------------- images
def load_image_folder(
    root: str | Path,
    *,
    size: int = 64,
    grayscale: bool = True,
    max_per_class: int | None = None,
    **_: Any,
) -> Dataset:
    """Load ``root/<class_name>/*.png`` into a flat pixel table.

    Each row is one image: the pixel columns are the flattened, resized image and
    ``label`` is the sub-folder name.  A ``__path__`` column keeps the original
    file location so the prediction pane can show the picture.
    """
    root = Path(root)
    if not root.is_dir():
        raise LoadError(f"'{root}' is not a folder.")

    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not class_dirs:
        raise LoadError(
            "Expected one sub-folder per class, e.g. images/cats/… and images/dogs/…"
        )

    # Multi-band or high-bit-depth rasters must not go through Pillow: it reads
    # only the first band and clamps float reflectance to zero, which would turn
    # a Sentinel-2 patch into a black square without any error.
    sample = _first_image(class_dirs)
    if sample is not None and sample.suffix.lower() in {".tif", ".tiff"} and _is_raster(sample):
        from dataio.raster import RasterError, raster_folder_to_tiles

        try:
            # No stretch: it is per-patch, and would erase the absolute
            # reflectance differences that separate the classes.
            frame, info, log = raster_folder_to_tiles(
                root, size=size, max_per_class=max_per_class, stretch=False
            )
        except RasterError as exc:
            raise LoadError(str(exc)) from exc

        dataset = Dataset(
            name=root.name,
            frame=frame,
            kind="raster",
            source_path=str(root),
            target="label",
            image_root=str(root),
            notes=f"{info.bands}-band raster patches ({info.dtype}). " + " | ".join(log),
        )
        dataset.feature_types = {c: "numeric" for c in frame.columns}
        dataset.feature_types["label"] = "categorical"
        dataset.feature_types["__path__"] = "image_path"
        return dataset

    from PIL import Image

    rows: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[str] = []
    for class_dir in class_dirs:
        files = [p for p in sorted(class_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
        if max_per_class:
            files = files[:max_per_class]
        for file in files:
            try:
                with Image.open(file) as img:
                    img = img.convert("L" if grayscale else "RGB")
                    img = img.resize((size, size))
                    rows.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)
            except Exception:
                continue  # skip unreadable images rather than aborting the load
            labels.append(class_dir.name)
            paths.append(str(file))

    if not rows:
        raise LoadError(f"No readable images found under '{root}'.")

    channels = 1 if grayscale else 3
    columns = [f"px{i}" for i in range(size * size * channels)]
    frame = pd.DataFrame(np.vstack(rows), columns=columns)
    frame["label"] = labels
    frame["__path__"] = paths

    dataset = Dataset(
        name=root.name,
        frame=frame,
        kind="image",
        source_path=str(root),
        target="label",
        image_root=str(root),
        notes=f"{len(class_dirs)} classes, {size}x{size}px, "
              f"{'grayscale' if grayscale else 'RGB'}",
    )
    dataset.feature_types = {c: "numeric" for c in columns}
    dataset.feature_types["label"] = "categorical"
    dataset.feature_types["__path__"] = "image_path"
    return dataset


# -------------------------------------------------------------------- profiling
def infer_feature_types(frame: pd.DataFrame) -> dict[str, str]:
    """Classify each column as numeric / categorical / datetime / text / image_path."""
    types: dict[str, str] = {}
    n_rows = max(len(frame), 1)

    for column in frame.columns:
        series = frame[column]
        name = str(column)

        if pd.api.types.is_datetime64_any_dtype(series):
            types[name] = "datetime"
            continue
        if pd.api.types.is_bool_dtype(series):
            types[name] = "categorical"
            continue
        if pd.api.types.is_numeric_dtype(series):
            # Low-cardinality integers are usually codes, not measurements.
            unique = series.nunique(dropna=True)
            if unique <= 2 and set(series.dropna().unique()) <= {0, 1}:
                types[name] = "categorical"
            else:
                types[name] = "numeric"
            continue

        non_null = series.dropna().astype(str)
        if non_null.empty:
            types[name] = "categorical"
            continue

        sample = non_null.head(200)
        if _looks_like_paths(sample):
            types[name] = "image_path"
            continue
        if _parses_as_datetime(sample):
            types[name] = "datetime"
            continue

        unique_ratio = non_null.nunique() / n_rows
        mean_length = float(sample.str.len().mean())
        mean_words = float(sample.str.split().str.len().mean())
        if mean_words >= 4 and mean_length >= 25 and unique_ratio > 0.4:
            types[name] = "text"
        else:
            types[name] = "categorical"
    return types


def _looks_like_paths(sample: pd.Series) -> bool:
    hits = sample.str.lower().str.endswith(tuple(IMAGE_SUFFIXES))
    return bool(hits.mean() > 0.8)


def _parses_as_datetime(sample: pd.Series) -> bool:
    if sample.str.fullmatch(r"[-+]?\d*\.?\d+").mean() > 0.5:
        return False  # plain numbers stored as strings
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return False
    return bool(parsed.notna().mean() > 0.9)


def _finish(frame: pd.DataFrame, path: Path) -> Dataset:
    frame = _clean_frame(frame)
    dataset = Dataset(name=path.stem, frame=frame, source_path=str(path))
    dataset.feature_types = infer_feature_types(frame)
    if any(t == "datetime" for t in dataset.feature_types.values()):
        dataset.datetime_column = next(
            c for c, t in dataset.feature_types.items() if t == "datetime"
        )
    return dataset


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and drop the index columns spreadsheets leave behind."""
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]

    junk = [
        c
        for c in frame.columns
        if c.lower() in {"unnamed: 0", ""} and frame[c].is_monotonic_increasing
    ]
    if junk:
        frame = frame.drop(columns=junk)

    # De-duplicate column names so downstream selection by name is unambiguous.
    seen: dict[str, int] = {}
    renamed = []
    for column in frame.columns:
        if column in seen:
            seen[column] += 1
            renamed.append(f"{column}_{seen[column]}")
        else:
            seen[column] = 0
            renamed.append(column)
    frame.columns = renamed
    return frame


def frame_from_records(records: Iterable[dict[str, Any]], name: str = "dataset") -> Dataset:
    """Build a Dataset from in-memory records (used by scenario templates)."""
    frame = pd.DataFrame(list(records))
    dataset = Dataset(name=name, frame=frame)
    dataset.feature_types = infer_feature_types(frame)
    return dataset
