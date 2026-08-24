"""Generate the sample datasets that ship with the studio.

Everything here is either bundled with scikit-learn or synthesised from a fixed
seed, so the studio stays fully offline and every scenario is reproducible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import DATASETS_DIR

SEED = 42


def build_all(force: bool = False) -> dict[str, Path]:
    """Create every sample dataset, skipping ones that already exist."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    build_landcover_raster(force=force)
    builders = {
        "iris": build_iris,
        "california_housing": build_housing,
        "titanic": build_titanic,
        "digits": build_digits,
        "stock_prices": build_stock,
        "ecommerce_customers": build_customers,
        "product_reviews": build_reviews,
        "medical_diagnosis": build_medical,
    }
    paths: dict[str, Path] = {}
    for name, builder in builders.items():
        target = DATASETS_DIR / f"{name}.csv"
        if force or not target.exists():
            builder().to_csv(target, index=False)
        paths[name] = target
    return paths


def build_iris() -> pd.DataFrame:
    from sklearn.datasets import load_iris

    data = load_iris(as_frame=True)
    frame = data.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )
    frame["species"] = frame.pop("target").map(dict(enumerate(data.target_names)))
    return frame


def build_housing() -> pd.DataFrame:
    """California housing; falls back to a synthetic table if the download cache is empty."""
    try:
        from sklearn.datasets import fetch_california_housing

        data = fetch_california_housing(as_frame=True, download_if_missing=False)
        frame = data.frame.rename(columns={"MedHouseVal": "median_house_value"})
        return frame.sample(n=min(6000, len(frame)), random_state=SEED).reset_index(drop=True)
    except Exception:
        return _synthetic_housing()


def _synthetic_housing(n: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    income = np.clip(rng.lognormal(1.2, 0.5, n), 0.5, 15)
    rooms = np.clip(rng.normal(5.4, 1.1, n), 1, 12)
    age = rng.integers(1, 52, n).astype(float)
    population = np.clip(rng.lognormal(7.0, 0.7, n), 50, 20000)
    occupancy = np.clip(rng.normal(3.0, 0.8, n), 1, 8)
    latitude = rng.uniform(32.5, 42.0, n)
    longitude = rng.uniform(-124.3, -114.3, n)

    # A believable, mostly-linear price surface plus coastal premium and noise.
    coastal = np.exp(-((longitude + 122.0) ** 2) / 8.0)
    value = (
        0.42 * income
        + 0.15 * rooms
        - 0.004 * age
        + 0.9 * coastal
        - 0.03 * occupancy
        + rng.normal(0, 0.35, n)
    )
    return pd.DataFrame(
        {
            "MedInc": income.round(4),
            "HouseAge": age,
            "AveRooms": rooms.round(4),
            "AveBedrms": np.clip(rooms / rng.uniform(3.5, 6.0, n), 0.5, 3).round(4),
            "Population": population.round(0),
            "AveOccup": occupancy.round(4),
            "Latitude": latitude.round(3),
            "Longitude": longitude.round(3),
            "median_house_value": np.clip(value, 0.15, 5.0).round(4),
        }
    )


def build_titanic(n: int = 891) -> pd.DataFrame:
    """Titanic-style passenger data: mixed types, real missingness, known biases."""
    rng = np.random.default_rng(SEED)

    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    age = np.where(
        pclass == 1, rng.normal(38, 14, n), np.where(pclass == 2, rng.normal(30, 13, n), rng.normal(25, 12, n))
    ).clip(0.5, 80).round(1)
    sibsp = rng.choice([0, 1, 2, 3, 4], n, p=[0.68, 0.23, 0.05, 0.02, 0.02])
    parch = rng.choice([0, 1, 2, 3], n, p=[0.76, 0.13, 0.09, 0.02])
    fare = np.where(pclass == 1, rng.lognormal(4.0, 0.7, n), np.where(pclass == 2, rng.lognormal(2.9, 0.5, n), rng.lognormal(2.2, 0.5, n))).round(2)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])

    # "Women and children first", strongly modulated by class.
    logit = (
        1.1
        + 2.5 * (sex == "female")
        + 0.9 * (pclass == 1)
        + 0.25 * (pclass == 2)
        - 0.02 * age
        + 0.6 * ((age < 12) & (sex == "male"))
        - 0.25 * sibsp
        + 0.0035 * fare
        - 2.6
    )
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    frame = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n + 1),
            "Pclass": pclass,
            "Name": [f"Passenger {i}" for i in range(1, n + 1)],
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Ticket": [f"T{rng.integers(10000, 99999)}" for _ in range(n)],
            "Fare": fare,
            "Cabin": [
                f"{rng.choice(list('ABCDE'))}{rng.integers(1, 130)}" if p == 1 and rng.random() < 0.7 else None
                for p in pclass
            ],
            "Embarked": embarked,
            "Survived": survived,
        }
    )
    # Realistic missingness: ~20% of ages unknown, a couple of unknown ports.
    frame.loc[rng.choice(n, int(n * 0.20), replace=False), "Age"] = np.nan
    frame.loc[rng.choice(n, 2, replace=False), "Embarked"] = None
    return frame


def build_digits() -> pd.DataFrame:
    """8x8 handwritten digits, flattened to one row per image."""
    from sklearn.datasets import load_digits

    data = load_digits()
    frame = pd.DataFrame(
        data.data / 16.0, columns=[f"px{i}" for i in range(data.data.shape[1])]
    ).round(4)
    frame["digit"] = data.target
    return frame


def build_stock(n: int = 1200) -> pd.DataFrame:
    """A synthetic daily price series with trend, seasonality and volatility clustering."""
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2019-01-01", periods=n)

    # GARCH-flavoured volatility so the series is not trivially predictable.
    volatility = np.zeros(n)
    volatility[0] = 0.012
    shocks = rng.normal(0, 1, n)
    for t in range(1, n):
        volatility[t] = np.sqrt(1e-5 + 0.08 * (volatility[t - 1] * shocks[t - 1]) ** 2 + 0.90 * volatility[t - 1] ** 2)

    drift = 0.0004
    seasonal = 0.0009 * np.sin(2 * np.pi * np.arange(n) / 252)
    returns = drift + seasonal + volatility * shocks
    close = 100 * np.exp(np.cumsum(returns))

    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.002, n))
    volume = (rng.lognormal(13.6, 0.45, n) * (1 + 6 * np.abs(returns))).round(0)

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_.round(2),
            "high": np.maximum.reduce([high, open_, close]).round(2),
            "low": np.minimum.reduce([low, open_, close]).round(2),
            "close": close.round(2),
            "volume": volume,
            "returns": np.round(returns, 6),
        }
    )


def build_customers(n: int = 1500) -> pd.DataFrame:
    """E-commerce customers drawn from four latent segments, for clustering."""
    rng = np.random.default_rng(SEED)

    # (recency days, frequency, avg order value, tenure months, share)
    segments = [
        ("champions", 12, 28, 180, 34, 0.18),
        ("loyal", 38, 14, 95, 26, 0.30),
        ("at_risk", 140, 6, 70, 30, 0.28),
        ("bargain", 55, 9, 32, 18, 0.24),
    ]
    rows = []
    for name, recency, frequency, value, tenure, share in segments:
        count = int(n * share)
        rows.append(
            pd.DataFrame(
                {
                    "recency_days": np.clip(rng.normal(recency, recency * 0.35, count), 1, 400).round(0),
                    "frequency": np.clip(rng.normal(frequency, frequency * 0.35, count), 1, None).round(0),
                    "avg_order_value": np.clip(rng.normal(value, value * 0.3, count), 5, None).round(2),
                    "tenure_months": np.clip(rng.normal(tenure, 8, count), 1, 72).round(0),
                    "categories_browsed": np.clip(rng.poisson(6, count), 1, 20),
                    "support_tickets": rng.poisson(1.2, count),
                    "discount_rate": np.clip(rng.normal(0.35 if name == "bargain" else 0.12, 0.08, count), 0, 0.7).round(3),
                    "true_segment": name,
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True)
    frame["total_spend"] = (frame["frequency"] * frame["avg_order_value"]).round(2)
    frame["customer_id"] = np.arange(1, len(frame) + 1)
    return frame.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def build_reviews(n: int = 1400) -> pd.DataFrame:
    """Product reviews with sentiment labels, assembled from phrase banks.

    The banks deliberately overlap: shared aspect words, hedges, negations and a
    slice of genuinely mixed reviews.  Without that the classes separate
    perfectly and every model scores 1.0, which teaches nothing.
    """
    rng = np.random.default_rng(SEED)

    # Aspect nouns are shared across all sentiments, so vocabulary alone is not
    # enough - the model has to pick up on the surrounding wording.
    aspects = ["the battery", "the build quality", "the screen", "shipping", "the packaging",
               "customer service", "the price", "setup", "the instructions", "the fit"]

    positive_openers = ["Absolutely love this", "Fantastic purchase", "Exceeded my expectations",
                        "Really impressed", "Great value", "Works perfectly", "Very happy with this"]
    positive_bodies = ["{a} is outstanding", "{a} was better than I hoped", "{a} works exactly as promised",
                       "no problems at all with {a}", "{a} is worth every penny",
                       "{a} held up well after a month"]
    positive_closers = ["Would buy again.", "Highly recommended.", "Five stars.",
                        "My whole family loves it.", "No complaints."]

    negative_openers = ["Very disappointed", "Complete waste of money", "Do not buy this",
                        "Terrible experience", "Regret this purchase", "Broke almost immediately"]
    negative_bodies = ["{a} is cheap and flimsy", "{a} stopped working after two weeks",
                       "{a} never lived up to the description", "{a} was a total letdown",
                       "{a} failed within days", "{a} arrived damaged"]
    negative_closers = ["Returning it tomorrow.", "Avoid.", "One star, and that is generous.",
                        "Save your money.", "Deeply unimpressed."]

    neutral_openers = ["It is okay", "Does the job", "Reasonable for the price",
                       "Mixed feelings", "Hard to say"]
    neutral_bodies = ["{a} is fine, nothing special", "{a} works as described, no surprises",
                      "{a} has good points and bad ones", "{a} is about average for this price",
                      "{a} is acceptable but not memorable"]
    neutral_closers = ["Might buy again.", "Fine, I suppose.", "Neither impressed nor annoyed.",
                       "It is what it is."]

    # Hedges and contrasts that blur the boundary between the classes.
    hedges = ["", "Honestly, ", "To be fair, ", "That said, ", "Overall, "]
    contrasts = [
        "", "", "",
        " Though {a} could definitely be better.",
        " On the other hand {a} disappointed me.",
        " Still, {a} was a pleasant surprise.",
    ]

    banks = {
        "positive": (positive_openers, positive_bodies, positive_closers, 0.40),
        "negative": (negative_openers, negative_bodies, negative_closers, 0.36),
        "neutral": (neutral_openers, neutral_bodies, neutral_closers, 0.24),
    }

    def phrase(template: str) -> str:
        return template.format(a=rng.choice(aspects))

    rows = []
    for sentiment, (openers, bodies, closers, share) in banks.items():
        for _ in range(int(n * share)):
            text = (
                f"{rng.choice(hedges)}{rng.choice(openers)} - {phrase(rng.choice(bodies))}. "
                f"{phrase(rng.choice(bodies)).capitalize()}."
                f"{phrase(rng.choice(contrasts))} {rng.choice(closers)}"
            )
            rating = {"positive": rng.integers(4, 6), "negative": rng.integers(1, 3),
                      "neutral": 3}[sentiment]
            rows.append(
                {
                    "review_text": text.strip(),
                    "rating": int(rating),
                    "verified_purchase": bool(rng.random() < 0.8),
                    "helpful_votes": int(rng.poisson(3)),
                    "sentiment": sentiment,
                }
            )

    frame = pd.DataFrame(rows)

    # ~6% of real-world labels are simply wrong; keep the task honest.
    noisy = rng.choice(len(frame), int(len(frame) * 0.06), replace=False)
    labels = ["positive", "negative", "neutral"]
    frame.loc[noisy, "sentiment"] = [
        rng.choice([l for l in labels if l != current])
        for current in frame.loc[noisy, "sentiment"]
    ]
    return frame.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def build_landcover_raster(*, size: int = 256, force: bool = False) -> dict[str, Path]:
    """Write a synthetic 6-band GeoTIFF scene plus its land-cover label raster.

    Band order follows the Sentinel-2 6-band preset (blue, green, red, NIR,
    SWIR1, SWIR2) and the reflectance values are drawn from realistic per-class
    spectral signatures, so NDVI/NDWI behave the way they do on real imagery.
    Written as float32 with a CRS and a nodata value, which is exactly the shape
    of file that Pillow silently destroys.
    """
    from utils import optional

    scene_path = DATASETS_DIR / "landcover_scene.tif"
    label_path = DATASETS_DIR / "landcover_labels.tif"
    if not force and scene_path.exists() and label_path.exists():
        return {"scene": scene_path, "labels": label_path}
    if not optional.has("rasterio"):
        return {}

    rng = np.random.default_rng(SEED)

    # Mean reflectance per class, per band: blue, green, red, NIR, SWIR1, SWIR2.
    signatures = {
        1: ("water",       [0.045, 0.055, 0.035, 0.015, 0.008, 0.005]),
        2: ("forest",      [0.030, 0.055, 0.032, 0.360, 0.150, 0.065]),
        3: ("grassland",   [0.055, 0.090, 0.075, 0.270, 0.220, 0.120]),
        4: ("bare_soil",   [0.130, 0.165, 0.210, 0.260, 0.330, 0.290]),
        5: ("built_up",    [0.150, 0.160, 0.175, 0.200, 0.245, 0.230]),
    }

    # Smooth random fields give contiguous, map-like regions rather than noise.
    def smooth_field(scale: int) -> np.ndarray:
        coarse = rng.normal(size=(scale, scale))
        rows = np.linspace(0, scale - 1, size)
        cols = np.linspace(0, scale - 1, size)
        grid = coarse[np.round(rows).astype(int)][:, np.round(cols).astype(int)]
        # Box blur, repeated, to soften the blocky upsampling.
        for _ in range(3):
            padded = np.pad(grid, 2, mode="edge")
            grid = sum(
                padded[i:i + size, j:j + size] for i in range(5) for j in range(5)
            ) / 25.0
        return grid

    wetness = smooth_field(8)
    vegetation = smooth_field(12)
    urban = smooth_field(10)

    labels = np.full((size, size), 3, dtype=np.uint8)          # grassland default
    labels[vegetation > 0.35] = 2                              # forest
    labels[(urban > 0.45) & (vegetation < 0.2)] = 5            # built-up
    labels[(wetness < -0.45)] = 1                              # water
    labels[(vegetation < -0.35) & (wetness > -0.2) & (urban < 0.3)] = 4  # bare soil

    scene = np.zeros((6, size, size), dtype=np.float32)
    for code, (_, means) in signatures.items():
        mask = labels == code
        count = int(mask.sum())
        if not count:
            continue
        for band, mean in enumerate(means):
            # Per-class spectral variability plus a little sensor noise.
            scene[band][mask] = rng.normal(mean, mean * 0.18 + 0.004, count)
    scene += rng.normal(0, 0.004, scene.shape).astype(np.float32)
    scene = np.clip(scene, 0.0, 1.2).astype(np.float32)

    # A nodata corner, because real scenes have them and the reader must mask it.
    nodata = -9999.0
    scene[:, : size // 16, : size // 16] = nodata
    labels[: size // 16, : size // 16] = 0

    rasterio = optional.require("rasterio")
    from rasterio.transform import from_origin

    transform = from_origin(400000.0, 4600000.0, 10.0, 10.0)   # 10 m pixels, UTM-like
    band_names = ["blue", "green", "red", "nir", "swir1", "swir2"]

    with rasterio.open(
        scene_path, "w", driver="GTiff", height=size, width=size, count=6,
        dtype="float32", crs="EPSG:32633", transform=transform, nodata=nodata,
        compress="deflate",
    ) as destination:
        destination.write(scene)
        for index, name in enumerate(band_names, start=1):
            destination.set_band_description(index, name)

    with rasterio.open(
        label_path, "w", driver="GTiff", height=size, width=size, count=1,
        dtype="uint8", crs="EPSG:32633", transform=transform, nodata=0,
        compress="deflate",
    ) as destination:
        destination.write(labels[np.newaxis, :, :])
        destination.set_band_description(1, "landcover_class")

    return {"scene": scene_path, "labels": label_path}


def build_medical(n: int = 2000, positive_rate: float = 0.07) -> pd.DataFrame:
    """Imbalanced diagnostic screening data with clinically plausible signals."""
    rng = np.random.default_rng(SEED)

    age = np.clip(rng.normal(52, 15, n), 18, 95).round(0)
    bmi = np.clip(rng.normal(27.5, 5.5, n), 15, 55).round(1)
    glucose = np.clip(rng.normal(100, 22, n), 55, 300).round(0)
    systolic = np.clip(rng.normal(126, 17, n), 85, 210).round(0)
    cholesterol = np.clip(rng.normal(196, 40, n), 100, 400).round(0)
    smoker = rng.random(n) < 0.22
    family_history = rng.random(n) < 0.18
    exercise = np.clip(rng.normal(3.2, 2.0, n), 0, 14).round(1)
    crp = np.clip(rng.lognormal(0.4, 0.8, n), 0.1, 40).round(2)

    logit = (
        0.045 * (age - 52)
        + 0.075 * (bmi - 27.5)
        + 0.030 * (glucose - 100)
        + 0.020 * (systolic - 126)
        + 0.006 * (cholesterol - 196)
        + 0.85 * smoker
        + 1.05 * family_history
        - 0.16 * exercise
        + 0.11 * crp
    )
    # Shift the intercept so the positive rate lands where we want it.
    intercept = np.quantile(logit, 1 - positive_rate)
    probability = 1 / (1 + np.exp(-(logit - intercept)))
    diagnosis = (rng.random(n) < probability).astype(int)

    frame = pd.DataFrame(
        {
            "patient_id": np.arange(1, n + 1),
            "age": age,
            "bmi": bmi,
            "glucose_mg_dl": glucose,
            "systolic_bp": systolic,
            "cholesterol": cholesterol,
            "smoker": smoker.astype(int),
            "family_history": family_history.astype(int),
            "exercise_hours_week": exercise,
            "c_reactive_protein": crp,
            "diagnosis": diagnosis,
        }
    )
    # Lab values are missing for some patients, as they would be in practice.
    frame.loc[rng.choice(n, int(n * 0.08), replace=False), "c_reactive_protein"] = np.nan
    frame.loc[rng.choice(n, int(n * 0.04), replace=False), "cholesterol"] = np.nan
    return frame
