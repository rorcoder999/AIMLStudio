"""Image preprocessing, augmentation and classical feature extraction.

Pillow does the heavy lifting so the module works without OpenCV; OpenCV and
scikit-image unlock SIFT/ORB and HOG descriptors when they are installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from utils import optional

AUGMENTATIONS = {
    "rotate": "Random rotation (+/-15 degrees)",
    "hflip": "Horizontal flip",
    "vflip": "Vertical flip",
    "brightness": "Brightness jitter",
    "contrast": "Contrast jitter",
    "zoom": "Random zoom",
    "shift": "Random translation",
    "noise": "Gaussian noise",
}

FEATURE_METHODS = {
    "pixels": "Raw pixels",
    "histogram": "Intensity histogram",
    "hog": "HOG descriptor (scikit-image)",
    "orb": "ORB keypoints (OpenCV)",
    "sift": "SIFT keypoints (OpenCV)",
}


def load_image(path: str | Path, *, size: int = 64, grayscale: bool = True) -> np.ndarray:
    """Load one image as a float array scaled to ``[0, 1]``."""
    with Image.open(path) as img:
        img = img.convert("L" if grayscale else "RGB").resize((size, size))
        return np.asarray(img, dtype=np.float32) / 255.0


def to_vector(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float32).ravel()


# ------------------------------------------------------------------ augmenting
def augment(
    array: np.ndarray, methods: list[str], *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Apply the selected augmentations to a ``[0, 1]`` image array."""
    rng = rng or np.random.default_rng()
    working = np.clip(np.asarray(array, dtype=np.float32), 0.0, 1.0)
    image = Image.fromarray((working * 255).astype(np.uint8))

    for method in methods:
        if method == "rotate":
            image = image.rotate(float(rng.uniform(-15, 15)), resample=Image.BILINEAR, fillcolor=0)
        elif method == "hflip" and rng.random() < 0.5:
            image = ImageOps.mirror(image)
        elif method == "vflip" and rng.random() < 0.5:
            image = ImageOps.flip(image)
        elif method == "brightness":
            image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.7, 1.3)))
        elif method == "contrast":
            image = ImageEnhance.Contrast(image).enhance(float(rng.uniform(0.7, 1.3)))
        elif method == "zoom":
            width, height = image.size
            factor = float(rng.uniform(0.8, 1.0))
            box_w, box_h = int(width * factor), int(height * factor)
            left = int(rng.integers(0, max(1, width - box_w + 1)))
            top = int(rng.integers(0, max(1, height - box_h + 1)))
            image = image.crop((left, top, left + box_w, top + box_h)).resize((width, height))
        elif method == "shift":
            width, height = image.size
            dx = int(rng.integers(-width // 8, width // 8 + 1))
            dy = int(rng.integers(-height // 8, height // 8 + 1))
            image = image.transform(image.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=0)

    result = np.asarray(image, dtype=np.float32) / 255.0
    if "noise" in methods:
        result = np.clip(result + rng.normal(0, 0.03, result.shape).astype(np.float32), 0.0, 1.0)
    return result


def mixup(
    features: np.ndarray, labels: np.ndarray, *, alpha: float = 0.2, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Mixup augmentation: convex combinations of sample pairs and their labels."""
    rng = rng or np.random.default_rng()
    n_samples = len(features)
    if n_samples < 2:
        return features, labels
    weights = rng.beta(alpha, alpha, size=n_samples).astype(np.float32)
    weights = np.maximum(weights, 1 - weights).reshape(-1, *([1] * (features.ndim - 1)))
    order = rng.permutation(n_samples)
    mixed = weights * features + (1 - weights) * features[order]
    return mixed, np.where(weights.ravel() >= 0.5, labels, labels[order])


def expand_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    methods: list[str],
    *,
    factor: int = 2,
    image_size: int = 64,
    channels: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Grow a flattened image matrix by generating ``factor - 1`` augmented copies."""
    if not methods or factor < 2:
        return features, labels

    rng = np.random.default_rng(seed)
    shape = (image_size, image_size) if channels == 1 else (image_size, image_size, channels)
    extra_features: list[np.ndarray] = []
    extra_labels: list[Any] = []

    for _ in range(factor - 1):
        for row, label in zip(features, labels):
            try:
                image = np.asarray(row, dtype=np.float32).reshape(shape)
            except ValueError:
                return features, labels  # flattened size does not match; skip silently
            extra_features.append(augment(image, methods, rng=rng).ravel())
            extra_labels.append(label)

    return (
        np.vstack([features, np.vstack(extra_features)]),
        np.concatenate([np.asarray(labels), np.asarray(extra_labels)]),
    )


# ---------------------------------------------------------- feature extraction
def extract_features(array: np.ndarray, method: str = "pixels", *, n_keypoints: int = 32) -> np.ndarray:
    """Convert one image into a fixed-length feature vector."""
    if method == "pixels":
        return to_vector(array)
    if method == "histogram":
        counts, _ = np.histogram(array, bins=32, range=(0.0, 1.0))
        return counts.astype(np.float32) / max(array.size, 1)
    if method == "hog":
        return _hog_features(array)
    if method in {"orb", "sift"}:
        return _keypoint_features(array, method, n_keypoints)
    return to_vector(array)


def _hog_features(array: np.ndarray) -> np.ndarray:
    if not optional.has("skimage"):
        raise ImportError(optional.missing_reason("skimage"))
    from skimage.feature import hog  # type: ignore[import-not-found]

    image = array if array.ndim == 2 else array.mean(axis=2)
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    ).astype(np.float32)


def _keypoint_features(array: np.ndarray, method: str, n_keypoints: int) -> np.ndarray:
    """Bag-of-descriptors: mean and std of the strongest ORB/SIFT descriptors."""
    if not optional.has("cv2"):
        raise ImportError(optional.missing_reason("cv2"))
    cv2 = optional.require("cv2")

    image = array if array.ndim == 2 else array.mean(axis=2)
    image_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    if method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise ImportError("This OpenCV build does not include SIFT; use ORB instead.")
        detector = cv2.SIFT_create(nfeatures=n_keypoints)
        width = 128
    else:
        detector = cv2.ORB_create(nfeatures=n_keypoints)
        width = 32

    _, descriptors = detector.detectAndCompute(image_u8, None)
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(width * 2, dtype=np.float32)
    descriptors = descriptors.astype(np.float32)
    return np.concatenate([descriptors.mean(axis=0), descriptors.std(axis=0)]).astype(np.float32)


def preview_grid(
    paths: list[str], *, size: int = 64, columns: int = 4, rows: int = 3
) -> np.ndarray:
    """Tile the first ``columns * rows`` images into one array for the preview pane."""
    tiles: list[np.ndarray] = []
    for path in paths[: columns * rows]:
        try:
            tiles.append(load_image(path, size=size, grayscale=True))
        except Exception:
            tiles.append(np.zeros((size, size), dtype=np.float32))
    while len(tiles) < columns * rows:
        tiles.append(np.zeros((size, size), dtype=np.float32))

    grid_rows = [np.hstack(tiles[r * columns : (r + 1) * columns]) for r in range(rows)]
    return np.vstack(grid_rows)


def restore_image(row: np.ndarray, size: int, channels: int = 1) -> np.ndarray:
    """Reshape a flattened pixel row back into a displayable image."""
    array = np.asarray(row, dtype=np.float32)
    shape = (size, size) if channels == 1 else (size, size, channels)
    expected = int(np.prod(shape))
    if array.size < expected:
        array = np.pad(array, (0, expected - array.size))
    return array[:expected].reshape(shape)


def infer_image_geometry(n_features: int) -> tuple[int, int]:
    """Guess (side, channels) for a flattened image row."""
    side = int(round(np.sqrt(n_features)))
    if side * side == n_features:
        return side, 1
    side = int(round(np.sqrt(n_features / 3)))
    if side * side * 3 == n_features:
        return side, 3
    return 0, 0
