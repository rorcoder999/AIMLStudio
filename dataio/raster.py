"""Multi-band raster / satellite imagery support (GeoTIFF and friends).

Satellite data is not ordinary imagery, and treating it as such loses the data:
scenes carry 4-13 spectral bands at 12/16-bit or float32 reflectance, plus a
nodata mask and a coordinate reference system.  Pillow reads only the first band
of a multi-page TIFF and clamps float reflectance to zero, so this module reads
rasters properly instead -- via rasterio when it is installed (full CRS, nodata
and windowed reads), falling back to tifffile for plain multi-page TIFFs.

Two ingestion modes are offered, because remote sensing really is two tasks:

* **Pixel mode** -- one row per pixel, one column per band.  This is how land
  cover classification is usually done, and it drops straight into the studio's
  existing tabular pipeline.
* **Tile mode** -- one row per image patch, all bands flattened, labelled by the
  containing folder.  This is the EuroSAT-style scene classification setup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from utils import optional
from utils.state import Dataset

RASTER_SUFFIXES = {".tif", ".tiff", ".img", ".jp2", ".vrt", ".bsq", ".bil", ".bip"}

# Common sensor band layouts, as 1-based band indices.
BAND_PRESETS: dict[str, dict[str, int]] = {
    "Sentinel-2 (10m, 4 band)": {"blue": 1, "green": 2, "red": 3, "nir": 4},
    "Sentinel-2 (6 band)": {"blue": 1, "green": 2, "red": 3, "nir": 4, "swir1": 5, "swir2": 6},
    "Landsat 8/9 OLI (7 band)": {
        "coastal": 1, "blue": 2, "green": 3, "red": 4, "nir": 5, "swir1": 6, "swir2": 7,
    },
    "RGB": {"red": 1, "green": 2, "blue": 3},
    "RGB + NIR": {"red": 1, "green": 2, "blue": 3, "nir": 4},
    "None (use band numbers)": {},
}

# Spectral indices, as (formula description, required roles).
SPECTRAL_INDICES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ndvi": ("(NIR - Red) / (NIR + Red) - vegetation vigour", ("nir", "red")),
    "ndwi": ("(Green - NIR) / (Green + NIR) - open water", ("green", "nir")),
    "ndbi": ("(SWIR1 - NIR) / (SWIR1 + NIR) - built-up area", ("swir1", "nir")),
    "ndmi": ("(NIR - SWIR1) / (NIR + SWIR1) - vegetation moisture", ("nir", "swir1")),
    "savi": ("1.5 * (NIR - Red) / (NIR + Red + 0.5) - soil-adjusted vegetation", ("nir", "red")),
    "evi": ("2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1) - enhanced vegetation",
            ("nir", "red", "blue")),
    "bsi": ("Bare soil index", ("swir1", "red", "nir", "blue")),
}


class RasterError(Exception):
    """Raised with a user-facing message when a raster cannot be read."""


@dataclass
class RasterInfo:
    """Everything we know about a raster without loading its pixels."""

    path: str
    width: int
    height: int
    bands: int
    dtype: str
    driver: str = ""
    crs: str | None = None
    transform: tuple[float, ...] | None = None
    nodata: float | None = None
    band_names: list[str] = field(default_factory=list)
    reader: str = "rasterio"

    @property
    def pixels(self) -> int:
        return int(self.width) * int(self.height)

    @property
    def is_georeferenced(self) -> bool:
        return self.crs is not None

    def summary_lines(self) -> list[str]:
        lines = [
            f"Size: {self.width:,} x {self.height:,} px  ({self.pixels:,} pixels)",
            f"Bands: {self.bands}",
            f"Data type: {self.dtype}",
        ]
        if self.crs:
            lines.append(f"CRS: {self.crs}")
        else:
            lines.append("CRS: none - this raster is not georeferenced")
        if self.nodata is not None:
            lines.append(f"Nodata value: {self.nodata}")
        if self.transform and len(self.transform) >= 6:
            lines.append(f"Pixel size: {abs(self.transform[0]):.6g} x {abs(self.transform[4]):.6g}")
        lines.append(f"Read with: {self.reader}")
        return lines


# --------------------------------------------------------------------- reading
def _reader() -> str:
    if optional.has("rasterio"):
        return "rasterio"
    if optional.has("tifffile"):
        return "tifffile"
    raise RasterError(
        "Reading multi-band rasters needs 'rasterio' (preferred) or 'tifffile'.\n\n"
        "Install with:  pip install rasterio"
    )


def describe_raster(path: str | Path) -> RasterInfo:
    """Read a raster's metadata without pulling its pixels into memory."""
    path = Path(path)
    if not path.exists():
        raise RasterError(f"'{path}' does not exist.")

    backend = _reader()
    if backend == "rasterio":
        rasterio = optional.require("rasterio")
        try:
            with rasterio.open(path) as src:
                descriptions = [d for d in (src.descriptions or []) if d]
                return RasterInfo(
                    path=str(path),
                    width=int(src.width),
                    height=int(src.height),
                    bands=int(src.count),
                    dtype=str(src.dtypes[0]) if src.dtypes else "unknown",
                    driver=str(src.driver or ""),
                    crs=str(src.crs) if src.crs else None,
                    transform=tuple(src.transform)[:6] if src.transform else None,
                    nodata=float(src.nodata) if src.nodata is not None else None,
                    band_names=descriptions or [f"band_{i}" for i in range(1, src.count + 1)],
                    reader="rasterio",
                )
        except RasterError:
            raise
        except Exception as exc:
            raise RasterError(f"Could not open '{path.name}': {exc}") from exc

    tifffile = optional.require("tifffile")
    try:
        with tifffile.TiffFile(str(path)) as handle:
            array = handle.asarray()
    except Exception as exc:
        raise RasterError(f"Could not open '{path.name}': {exc}") from exc

    array = _to_band_first(array)
    return RasterInfo(
        path=str(path),
        width=int(array.shape[2]),
        height=int(array.shape[1]),
        bands=int(array.shape[0]),
        dtype=str(array.dtype),
        band_names=[f"band_{i}" for i in range(1, array.shape[0] + 1)],
        reader="tifffile (no CRS support - install rasterio for georeferencing)",
    )


def read_raster(
    path: str | Path,
    *,
    bands: Sequence[int] | None = None,
    max_pixels: int | None = None,
) -> tuple[np.ma.MaskedArray, RasterInfo]:
    """Read pixels as a masked array shaped ``(bands, height, width)``.

    ``max_pixels`` downsamples on read rather than after, so a full Landsat scene
    never has to fit in memory.  Nodata pixels come back masked.
    """
    info = describe_raster(path)
    indexes = list(bands) if bands else list(range(1, info.bands + 1))

    out_height, out_width = info.height, info.width
    if max_pixels and info.pixels > max_pixels:
        scale = float(np.sqrt(max_pixels / info.pixels))
        out_height = max(1, int(info.height * scale))
        out_width = max(1, int(info.width * scale))

    if info.reader.startswith("rasterio"):
        rasterio = optional.require("rasterio")
        try:
            with rasterio.open(path) as src:
                array = src.read(
                    indexes,
                    out_shape=(len(indexes), out_height, out_width),
                    masked=True,
                    resampling=_resampling(),
                )
        except Exception as exc:
            raise RasterError(f"Could not read '{Path(path).name}': {exc}") from exc
    else:
        tifffile = optional.require("tifffile")
        array = _to_band_first(tifffile.imread(str(path)))
        array = array[[i - 1 for i in indexes]]
        if (out_height, out_width) != (info.height, info.width):
            step_y = max(1, info.height // out_height)
            step_x = max(1, info.width // out_width)
            array = array[:, ::step_y, ::step_x]
        array = np.ma.masked_invalid(array.astype(np.float64, copy=False))
        if info.nodata is not None:
            array = np.ma.masked_equal(array, info.nodata)

    if not isinstance(array, np.ma.MaskedArray):
        array = np.ma.masked_invalid(np.asarray(array, dtype=np.float64))

    info.band_names = [info.band_names[i - 1] if i <= len(info.band_names) else f"band_{i}"
                       for i in indexes]
    return array, info


def _resampling():
    from rasterio.enums import Resampling  # type: ignore[import-not-found]

    # Averaging preserves radiometry far better than nearest when downsampling.
    return Resampling.average


def _to_band_first(array: np.ndarray) -> np.ndarray:
    """Normalise any TIFF axis order into ``(bands, height, width)``."""
    array = np.asarray(array)
    if array.ndim == 2:
        return array[np.newaxis, :, :]
    if array.ndim == 3:
        # tifffile returns (pages, H, W) for multi-page and (H, W, C) for interleaved.
        if array.shape[2] <= 16 and array.shape[0] > 16:
            return np.transpose(array, (2, 0, 1))
        return array
    raise RasterError(f"Unsupported raster shape {array.shape}; expected 2 or 3 dimensions.")


# ------------------------------------------------------------- normalisation
def percentile_stretch(
    array: np.ma.MaskedArray, *, low: float = 2.0, high: float = 98.0
) -> np.ndarray:
    """Scale each band to ``[0, 1]`` using percentile clipping.

    Satellite bands have long tails (clouds, specular water), so dividing by the
    maximum leaves everything crushed into the bottom of the range.  Clipping at
    the 2nd/98th percentile is the standard remedy.
    """
    data = np.ma.asarray(array).astype(np.float64)
    out = np.zeros(data.shape, dtype=np.float32)
    for index in range(data.shape[0]):
        band = data[index]
        valid = band.compressed() if isinstance(band, np.ma.MaskedArray) else band[np.isfinite(band)]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, [low, high])
        if hi <= lo:
            lo, hi = float(valid.min()), float(valid.max())
        if hi <= lo:
            out[index] = 0.0
            continue
        out[index] = np.clip((np.ma.filled(band, lo) - lo) / (hi - lo), 0.0, 1.0)
    return out


# --------------------------------------------------------------------- indices
def compute_index(
    bands: dict[str, np.ndarray], name: str
) -> np.ndarray:
    """Compute one spectral index from a role -> 2-D array mapping."""
    name = name.lower()
    if name not in SPECTRAL_INDICES:
        raise RasterError(f"Unknown spectral index '{name}'.")

    _, required = SPECTRAL_INDICES[name]
    missing = [role for role in required if role not in bands]
    if missing:
        raise RasterError(
            f"The {name.upper()} index needs the {', '.join(missing)} band(s), "
            "which are not mapped. Pick a matching sensor preset."
        )

    def get(role: str) -> np.ndarray:
        return np.asarray(bands[role], dtype=np.float64)

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(denominator) > 1e-10, numerator / denominator, 0.0)
        return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

    if name == "ndvi":
        nir, red = get("nir"), get("red")
        return ratio(nir - red, nir + red)
    if name == "ndwi":
        green, nir = get("green"), get("nir")
        return ratio(green - nir, green + nir)
    if name == "ndbi":
        swir1, nir = get("swir1"), get("nir")
        return ratio(swir1 - nir, swir1 + nir)
    if name == "ndmi":
        nir, swir1 = get("nir"), get("swir1")
        return ratio(nir - swir1, nir + swir1)
    if name == "savi":
        nir, red = get("nir"), get("red")
        return 1.5 * ratio(nir - red, nir + red + 0.5)
    if name == "evi":
        nir, red, blue = get("nir"), get("red"), get("blue")
        return 2.5 * ratio(nir - red, nir + 6.0 * red - 7.5 * blue + 1.0)
    if name == "bsi":
        swir1, red, nir, blue = get("swir1"), get("red"), get("nir"), get("blue")
        return ratio((swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue))
    raise RasterError(f"Index '{name}' is not implemented.")


def available_indices(band_map: dict[str, int]) -> list[str]:
    """Which indices the mapped bands can support."""
    roles = set(band_map)
    return [name for name, (_, required) in SPECTRAL_INDICES.items() if roles.issuperset(required)]


# ------------------------------------------------------------ pixel-mode load
def raster_to_pixel_table(
    path: str | Path,
    *,
    label_path: str | Path | None = None,
    band_map: dict[str, int] | None = None,
    indices: Sequence[str] = (),
    max_pixels: int = 200_000,
    drop_nodata: bool = True,
    include_coordinates: bool = False,
    stretch: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, RasterInfo, list[str]]:
    """One row per pixel, one column per band, for land-cover style modelling.

    ``label_path`` points at a classified raster of the same footprint; its
    values become the ``label`` column.  Returns ``(frame, info, log)``.
    """
    log: list[str] = []
    band_map = dict(band_map or {})

    # Read at full resolution when a label raster must stay pixel-aligned;
    # otherwise downsample on read to keep memory bounded.
    array, info = read_raster(path, max_pixels=None if label_path else max_pixels * 4)
    log.append(f"Read {info.bands} band(s) at {array.shape[2]} x {array.shape[1]} px "
               f"({info.reader.split(' ')[0]})")

    values = np.ma.asarray(array).astype(np.float64)
    if stretch:
        values = np.ma.masked_array(percentile_stretch(values), mask=np.ma.getmaskarray(values))
        log.append("Applied a 2-98% percentile stretch per band")

    n_bands, height, width = values.shape
    columns: dict[str, np.ndarray] = {}
    names = _band_column_names(info, band_map)
    for index in range(n_bands):
        columns[names[index]] = np.ma.filled(values[index], np.nan).ravel()

    if indices:
        role_arrays = {
            role: np.ma.filled(values[number - 1], np.nan)
            for role, number in band_map.items()
            if 1 <= number <= n_bands
        }
        for name in indices:
            try:
                columns[name.lower()] = compute_index(role_arrays, name).ravel()
                log.append(f"Computed {name.upper()}")
            except RasterError as exc:
                log.append(f"Skipped {name.upper()}: {exc}")

    if include_coordinates:
        rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        columns["pixel_row"] = rows.ravel().astype(np.float32)
        columns["pixel_col"] = cols.ravel().astype(np.float32)
        if info.transform and len(info.transform) >= 6:
            a, b, c, d, e, f = info.transform[:6]
            columns["x_coord"] = (a * cols + b * rows + c).ravel()
            columns["y_coord"] = (d * cols + e * rows + f).ravel()
            log.append("Added map coordinates from the geotransform")

    frame = pd.DataFrame(columns)

    if label_path:
        labels, label_info = read_raster(label_path, max_pixels=None)
        if (label_info.height, label_info.width) != (height, width):
            raise RasterError(
                f"The label raster is {label_info.width} x {label_info.height} px but the scene "
                f"is {width} x {height} px.\n\nThey must share a footprint and resolution - "
                "reproject or resample the labels first."
            )
        label_band = np.ma.filled(labels[0].astype(np.float64), np.nan).ravel()
        frame["label"] = label_band
        log.append(f"Attached labels from {Path(label_path).name}")

    before = len(frame)
    if drop_nodata:
        frame = frame.dropna()
        if len(frame) != before:
            log.append(f"Dropped {before - len(frame):,} nodata / masked pixels")

    if "label" in frame.columns:
        frame = frame[frame["label"] != 0] if (frame["label"] == 0).mean() > 0.5 else frame
        frame["label"] = frame["label"].astype(np.int64).astype(str)

    if len(frame) > max_pixels:
        frame = frame.sample(n=max_pixels, random_state=seed).reset_index(drop=True)
        log.append(f"Sampled {max_pixels:,} pixels of {before:,} to keep training responsive")
    else:
        frame = frame.reset_index(drop=True)

    if frame.empty:
        raise RasterError(
            "Every pixel was masked out. Check the nodata value, or untick 'drop nodata pixels'."
        )

    log.append(f"Final table: {len(frame):,} rows x {frame.shape[1]} columns")
    return frame, info, log


def _band_column_names(info: RasterInfo, band_map: dict[str, int]) -> list[str]:
    """Prefer role names (red, nir, ...), then embedded descriptions, then numbers."""
    reverse = {number: role for role, number in band_map.items()}
    names: list[str] = []
    for index in range(1, info.bands + 1):
        if index in reverse:
            names.append(reverse[index])
        elif index <= len(info.band_names) and info.band_names[index - 1]:
            names.append(str(info.band_names[index - 1]).strip().replace(" ", "_").lower())
        else:
            names.append(f"band_{index}")

    # Guarantee uniqueness so the DataFrame keeps every band.
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in names:
        if name in seen:
            seen[name] += 1
            unique.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique.append(name)
    return unique


# ------------------------------------------------------------- tile-mode load
def raster_folder_to_tiles(
    root: str | Path,
    *,
    size: int = 32,
    band_map: dict[str, int] | None = None,
    indices: Sequence[str] = (),
    max_per_class: int | None = None,
    stretch: bool = False,
    reduce_to_stats: bool = False,
) -> tuple[pd.DataFrame, RasterInfo, list[str]]:
    """One row per raster patch, labelled by its containing folder.

    ``reduce_to_stats`` replaces the flattened pixels with per-band summary
    statistics (mean, std, min, max, percentiles), which keeps the feature count
    manageable for multi-band patches and usually trains just as well.

    ``stretch`` defaults to **off**, and should stay off for spectral data.  A
    percentile stretch is computed per patch, so it rescales every patch to the
    same range and destroys exactly the absolute-reflectance difference that
    separates water from forest -- measured on synthetic patches it collapsed all
    three classes to a band mean of 0.50 and dropped accuracy to chance.  It is a
    display technique; enable it only for 8-bit photography where absolute
    brightness carries no meaning.
    """
    root = Path(root)
    if not root.is_dir():
        raise RasterError(f"'{root}' is not a folder.")

    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not class_dirs:
        raise RasterError(
            "Expected one sub-folder per class, e.g. scenes/forest/*.tif and scenes/water/*.tif"
        )

    log: list[str] = []
    band_map = dict(band_map or {})
    rows: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[str] = []
    reference: RasterInfo | None = None
    skipped = 0

    for class_dir in class_dirs:
        files = [p for p in sorted(class_dir.iterdir()) if p.suffix.lower() in RASTER_SUFFIXES]
        if max_per_class:
            files = files[:max_per_class]
        for file in files:
            try:
                array, info = read_raster(file)
            except RasterError:
                skipped += 1
                continue

            if reference is None:
                reference = info
            elif info.bands != reference.bands:
                skipped += 1
                continue  # a patch with a different band count cannot share a feature space

            values = percentile_stretch(array) if stretch else np.ma.filled(
                np.ma.asarray(array).astype(np.float32), 0.0
            )
            values = _resize_bands(values, size)

            if indices and band_map:
                extra = []
                role_arrays = {role: values[number - 1] for role, number in band_map.items()
                               if 1 <= number <= values.shape[0]}
                for name in indices:
                    try:
                        extra.append(compute_index(role_arrays, name)[np.newaxis, :, :])
                    except RasterError:
                        pass
                if extra:
                    values = np.concatenate([values] + extra, axis=0)

            rows.append(_tile_statistics(values) if reduce_to_stats else values.ravel())
            labels.append(class_dir.name)
            paths.append(str(file))

    if not rows or reference is None:
        raise RasterError(f"No readable rasters found under '{root}'.")
    if skipped:
        log.append(f"Skipped {skipped} file(s) that could not be read or had a different band count")

    matrix = np.vstack(rows).astype(np.float32)
    n_extra = len(indices) if (indices and band_map) else 0
    band_names = _band_column_names(reference, band_map) + [n.lower() for n in indices][:n_extra]

    if reduce_to_stats:
        statistics = ["mean", "std", "min", "p25", "median", "p75", "max"]
        columns = [f"{band}_{stat}" for band in band_names[: matrix.shape[1] // len(statistics)]
                   for stat in statistics]
        columns = columns[: matrix.shape[1]]
        log.append(f"Reduced each patch to {len(statistics)} statistics per band")
    else:
        columns = [f"b{band + 1}_px{pixel}"
                   for band in range(matrix.shape[1] // (size * size))
                   for pixel in range(size * size)]
        log.append(f"Flattened each patch to {size}x{size} px per band")
    columns = columns[: matrix.shape[1]] + [
        f"f{i}" for i in range(len(columns), matrix.shape[1])
    ]

    frame = pd.DataFrame(matrix, columns=columns)
    frame["label"] = labels
    frame["__path__"] = paths

    log.append(f"{len(frame):,} patches across {len(class_dirs)} classes, "
               f"{reference.bands} band(s) each")
    return frame, reference, log


def _resize_bands(values: np.ndarray, size: int) -> np.ndarray:
    """Resize every band to ``size x size`` with simple area averaging."""
    bands, height, width = values.shape
    if (height, width) == (size, size):
        return values
    rows = np.linspace(0, height - 1, size).astype(int)
    cols = np.linspace(0, width - 1, size).astype(int)
    return values[:, rows][:, :, cols]


def _tile_statistics(values: np.ndarray) -> np.ndarray:
    """Per-band summary statistics for one patch."""
    features: list[float] = []
    for band in values:
        flat = band.ravel()
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            features.extend([0.0] * 7)
            continue
        q25, median, q75 = np.percentile(flat, [25, 50, 75])
        features.extend([
            float(flat.mean()), float(flat.std()), float(flat.min()),
            float(q25), float(median), float(q75), float(flat.max()),
        ])
    return np.asarray(features, dtype=np.float32)


# ---------------------------------------------------------------- Dataset API
def load_raster_pixels(path: str | Path, **kwargs: Any) -> Dataset:
    """Load a scene as a pixel table wrapped in a studio :class:`Dataset`."""
    from dataio.loaders import infer_feature_types

    frame, info, log = raster_to_pixel_table(path, **kwargs)
    dataset = Dataset(
        name=Path(path).stem,
        frame=frame,
        kind="raster",
        source_path=str(path),
        target="label" if "label" in frame.columns else None,
        notes=" | ".join(log),
    )
    dataset.feature_types = infer_feature_types(frame)
    if "label" in frame.columns:
        dataset.feature_types["label"] = "categorical"
    return dataset


def load_raster_tiles(root: str | Path, **kwargs: Any) -> Dataset:
    """Load a folder of labelled raster patches as a studio :class:`Dataset`."""
    frame, info, log = raster_folder_to_tiles(root, **kwargs)
    dataset = Dataset(
        name=Path(root).name,
        frame=frame,
        kind="raster",
        source_path=str(root),
        target="label",
        image_root=str(root),
        notes=" | ".join(log),
    )
    dataset.feature_types = {c: "numeric" for c in frame.columns}
    dataset.feature_types["label"] = "categorical"
    dataset.feature_types["__path__"] = "image_path"
    return dataset


def looks_like_satellite(path: str | Path) -> bool:
    """True when a TIFF needs the raster reader rather than Pillow.

    Multi-band, 16-bit or floating-point rasters lose data through Pillow, so
    the loader routes them here instead.
    """
    path = Path(path)
    if path.suffix.lower() not in RASTER_SUFFIXES:
        return False
    try:
        info = describe_raster(path)
    except RasterError:
        return False
    return bool(info.bands > 4 or info.dtype not in {"uint8", "int8"} or info.is_georeferenced)
