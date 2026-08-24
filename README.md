# AI/ML Training Studio

A fully offline desktop workbench for training, evaluating, comparing and deploying machine
learning models across tabular, image, text and time-series data. Everything runs locally —
no accounts, no network calls, no telemetry.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Contents

- [Setup](#setup)
- [Quick start](#quick-start)
- [Feature walkthrough](#feature-walkthrough)
- [Scenarios](#scenarios)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Project structure](#project-structure)
- [File formats](#file-formats)
- [Optional dependencies](#optional-dependencies)
- [Design notes](#design-notes)
- [Troubleshooting](#troubleshooting)

---

## Setup

Requires **Python 3.11 or newer**.

```bash
git clone <your-repo> AIMLStudio
cd AIMLStudio
python -m venv .venv
```

Activate the environment — Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Then install and run:

```bash
pip install -r requirements.txt
python main.py
```

On Linux you may also need Tkinter:

```bash
sudo apt install python3-tk
```

`main.py` checks your environment before starting and prints exactly what is missing rather
than crashing with a traceback.

---

## Quick start

The fastest way to see everything working is a built-in scenario:

1. Launch the app: `python main.py`
2. Click **Load scenario** in the toolbar (or press `Ctrl+L`).
3. Pick **Titanic Survival** and press **Load this scenario**.
4. Go to **Train** (`Ctrl+T`) and press **Start training**.
5. Go to **Evaluate** (`Ctrl+E`) to read the confusion matrix, ROC curve and feature importance.
6. Go to **Compare**, press **Run AutoML leaderboard** on the Train page first if you want
   several models to rank.

Sample datasets are generated into `scenarios/datasets/` on first launch, so the studio works
with no internet connection.

---

## Feature walkthrough

### 1. Data management

- **Formats**: CSV, TSV, Excel (`.xlsx`, `.xls`), JSON (records, wrapped, or newline-delimited),
  Parquet, folders of images (`PNG/JPG/TIFF/BMP/WebP`) laid out one sub-folder per class, and
  **multi-band satellite rasters** (GeoTIFF, `.img`, `.jp2`, `.vrt`) — see below.
- **Automatic type detection** classifies every column as numeric, categorical, datetime, free
  text, or image path — using dtype, cardinality, word count and parse success, not just dtype.
- **Preview pane** shows the first N rows with sortable headers, plus per-column statistics:
  dtype, missing count and percentage, unique values, mean, std, min, quartiles, max.
- **Quality tab** surfaces concrete recommendations: columns that are mostly empty, heavy skew,
  high-cardinality categoricals, duplicate rows, class imbalance.
- **Charts tab** plots the target distribution, any column's histogram, the correlation matrix,
  and missingness by column.

### 1b. Satellite and multi-band rasters

Satellite imagery is not ordinary photography, and treating it as such loses the data. A
Sentinel-2 or Landsat scene carries 4–13 spectral bands at 12/16-bit or float32 reflectance, plus
a nodata mask and a coordinate reference system. Pillow reads only the first band of a multi-page
TIFF, clamps float reflectance to zero, and cannot open a compressed float GeoTIFF at all — so
`.tif` files are sniffed on load and routed to a proper raster reader (rasterio, falling back to
tifffile) whenever they are multi-band, high-bit-depth or georeferenced. Ordinary 8-bit RGB TIFFs
still take the normal image path.

Use **Data → Load raster / satellite…**. Two modes, because remote sensing is really two tasks:

**Pixel mode — land cover classification.** One row per pixel, one column per band, optionally
with a label raster supplying each pixel's class. This drops straight into the tabular pipeline,
which is how land cover classification is usually done. Nodata pixels are masked and dropped; a
full scene is randomly sampled (a Landsat scene has ~58 million pixels) so training stays
responsive. Optionally adds pixel row/column and map coordinates from the geotransform.

**Tile mode — scene classification.** One row per patch in a folder of class sub-folders, all
bands preserved. Either flattened pixels or per-band summary statistics (mean, std, min,
quartiles, max), which keeps the feature count sane for multi-band patches.

**Spectral indices** are computed from band maths, not learned: NDVI, NDWI, NDBI, NDMI, SAVI, EVI
and BSI. Pick a sensor preset (Sentinel-2 4/6-band, Landsat 8/9 OLI 7-band, RGB, RGB+NIR) to tell
the studio which band is which; the dialog auto-selects a preset matching the file's band count.

> **A caveat worth knowing.** Percentile stretching is computed *per patch*, so in tile mode it
> rescales every patch to the same range and destroys the absolute reflectance difference that
> separates water from forest. Measured on synthetic patches it collapsed all three classes to a
> band mean of 0.50 and dropped accuracy to chance. It is off by default and should stay off for
> spectral data — it is a display technique, not a feature-engineering one.

Segmentation (per-pixel labels with a U-Net) is **not** supported; that needs a different model
family than this studio's estimator-and-pipeline architecture.

### 2. Preprocessing

Every step below is fitted **inside the training fold**, never on the full dataset, so nothing
leaks into your test score.

| Group | Options |
|---|---|
| Numeric missing values | mean, median, mode, constant, KNN, iterative (MissForest-style), forward/back fill, drop rows |
| Scaling | standardise (z-score), min-max, robust, max-abs, quantile→normal, Yeo-Johnson power |
| Numeric transforms | signed log1p, polynomial features (degree 2–3, interactions only), quantile/uniform binning |
| Categorical | one-hot, ordinal/label, target encoding, frequency encoding, drop |
| Missing categories | mode, constant, forward/back fill, drop rows |
| Outliers | IQR (Tukey fences), z-score, Isolation Forest — clip or remove |
| Feature selection | variance threshold, SelectKBest (F-test or mutual information), RFE |
| Dimensionality | PCA, FastICA |
| Class imbalance | SMOTE, borderline SMOTE, SVM-SMOTE, ADASYN, random over/under sampling, class weights |
| Text | TF-IDF, bag-of-words, hashing vectoriser, configurable n-grams and vocabulary size |
| Time series | lag features, rolling mean/std/min/max, differencing, calendar features |
| Datetime | expanded to year, month, day, day-of-week, hour plus cyclical sin/cos encodings |

Press **Run preview** to see exactly how many features your configuration produces and what
they look like, before committing to a training run.

### 3. Models

49 model specifications across five tabs. Models needing an uninstalled library are shown
greyed out with the exact `pip install` command rather than hidden.

- **Regression** — Linear, Ridge, Lasso, ElasticNet, SVR, Decision Tree, Random Forest, Extra
  Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost, KNN, MLP
- **Classification** — Logistic Regression, SVM (RBF/linear/poly/sigmoid), Decision Tree,
  Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, CatBoost, Gaussian and
  Multinomial Naive Bayes, KNN, LDA, MLP
- **Clustering** — K-Means, DBSCAN, Agglomerative, Gaussian Mixture, Mean Shift
- **Dimensionality reduction** — PCA, t-SNE, UMAP, Truncated SVD
- **Deep learning** — dense networks, 2-D CNN, 1-D CNN, LSTM, GRU, autoencoder head

Hyperparameter forms are generated from each model's declared parameter specs, so sliders get
correct ranges and log-scaled parameters (learning rate, regularisation) slide in log space.

### 4. Hyperparameter tuning

- **Grid search** — every combination, with a guard against accidentally launching 10,000 fits.
- **Random search** — sample N combinations from the space.
- **Bayesian optimisation** — Gaussian-process surrogate via scikit-optimize, with live progress.
- **Warm start** — suggests hyperparameters from past experiments on similarly shaped data.

The summary panel tells you the total number of model fits before you start.

### 5. Training

- Runs on a worker thread; the UI stays responsive and you can **interrupt** at any point.
- Live loss/metric curves for neural networks, streamed per epoch.
- Logs fit time, inference time per row, peak memory and serialized model size.
- **Batch mode** trains every suitable model sequentially.
- **AutoML** picks a short-list from your data's shape and balance, trains them, and ranks them.

### 6. Evaluation

- **Regression** — MSE, RMSE, MAE, MAPE, R², adjusted R², explained variance, max error,
  median absolute error. Plots: actual vs predicted, residuals vs fitted, normal Q-Q.
- **Classification** — accuracy, balanced accuracy, precision, recall, F1 (weighted/macro/micro),
  ROC-AUC, PR-AUC, Cohen's kappa, Matthews correlation, log loss, plus per-class breakdown.
  Plots: confusion matrix, ROC, precision-recall, calibration, threshold sweep.
- **Clustering** — silhouette, Davies-Bouldin, Calinski-Harabasz, cluster count, noise points,
  plus a PCA-projected scatter.
- **Explanations** — model-native importances, permutation importance with error bars, SHAP
  (TreeExplainer or KernelExplainer with a time budget), 1-D and 2-D partial dependence.
- **Learning curves** — train vs validation score as the training set grows.

The Notes tab flags the majority-class baseline, so a 93%-accurate model on 7%-positive data is
called out rather than celebrated.

### 7. Comparison and ensembles

- Sortable leaderboard across every metric, with fit time and model size.
- Overlaid ROC curves, metric bars, and an accuracy-vs-training-cost scatter.
- **Voting** (soft/hard, weighted), **stacking** (choice of meta-learner, cross-validated), and
  **blending** (reuses fitted pipelines; weights optimisable by search).
- Blend contributions show what each base model brought to a prediction.
- **A/B testing** — McNemar's test for classifiers, paired t-test on squared errors for
  regressors, plus bootstrap confidence intervals.

### 8. Prediction

- **Single instance** — an auto-generated form with sensible defaults, showing the prediction
  and a class-probability chart.
- **Batch** — upload a file, get predictions with confidence and per-class probabilities; if the
  file contains the true labels it is scored automatically.
- **Drift check** — Population Stability Index per column against the training distribution.

### 9. Export and reporting

- Models as `.pkl`, `.joblib`, `.h5` (Keras) or `.onnx`.
- **PDF reports** with summary, dataset statistics, pipeline description, all metrics, charts and
  sample predictions.
- **HTML reports** — single self-contained file with embedded charts, light and dark aware.
- **Jupyter notebooks** that reproduce the pipeline as runnable code.
- **Projects** as `.aiml` — data, configuration, every run and its fitted model.
- **Experiment history** in SQLite, with a searchable model registry you can load models back from.

---

## Scenarios

| Scenario | Task | Teaches |
|---|---|---|
| Iris Classification | multi-class | The basics: scaling, cross-validation, confusion matrices |
| Housing Price Prediction | regression | Skewed features, outlier clipping, residual analysis |
| Titanic Survival | binary | Mixed types, real missingness, categorical encoding |
| Handwritten Digits | multi-class | Image data, classical ML vs a CNN |
| Stock Price Time-Series | regression | Chronological splits, lag features, **leakage avoidance** |
| Customer Segmentation | clustering | RFM features, choosing k by silhouette |
| Sentiment Analysis | multi-class | TF-IDF, why you must drop the `rating` column |
| Medical Diagnosis | imbalanced binary | SMOTE, PR-AUC, threshold tuning |
| Satellite Land Cover | multi-class | 6-band GeoTIFF, per-pixel classification, NDVI/NDWI |
| Custom | anything | Your own data, from scratch |

Each includes a walkthrough explaining what matters and why. The stock scenario deliberately
drops same-day open/high/low, because keeping them yields a fake R² near 1.0 — that is leakage,
not forecasting, and the walkthrough says so.

---

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+N` | New project |
| `Ctrl+O` | Open a project (`.aiml`) |
| `Ctrl+S` | Save project |
| `Ctrl+Shift+S` | Save project as |
| `Ctrl+D` | Load a data file |
| `Ctrl+L` | Open the scenario picker |
| `Ctrl+T` | Go to Train |
| `Ctrl+E` | Go to Evaluate |
| `Ctrl+R` | Start training |
| `Ctrl+.` | Interrupt training |
| `Ctrl+P` | Export a PDF report |
| `Ctrl+K` | Toggle dark / light theme |
| `Alt+1` … `Alt+9` | Jump to the nth sidebar page |
| `F1` | Help |
| `F5` | Refresh the current page |

---

## Project structure

```
AIMLStudio/
  main.py                  entry point with environment checks
  requirements.txt
  README.md
  utils/                   optional-dependency registry, settings, seeds, events, app state
  dataio/                  multi-format loaders, profiling, drift detection
  preprocessing/           pipeline builder, custom transformers, splitting, images, time series
  models/                  model registry, deep-learning backends, ensembles, compat wrappers
  training/                threaded trainer, hyperparameter search, AutoML
  evaluation/              metrics, matplotlib figures, SHAP / permutation / PDP
  reporting/               PDF, HTML and notebook export
  scenarios/               scenario templates and sample-dataset generators
  persistence/             SQLite experiment history, model registry, .aiml projects
  ui/                      app shell, dialogs
    pages/                 one module per screen
    widgets/               data table, plot frame, dynamic parameter form, cards
  workspace/               created at runtime: settings, database, models, projects, reports
```

---

## File formats

**`.aiml` projects** are JSON: dataset (inlined below 20,000 rows, otherwise referenced by path),
preprocessing configuration, split settings, every run's metrics and hyperparameters, and an
environment snapshot. Fitted estimators are too large for JSON, so they live in a sibling
`<name>_models/` folder and are referenced by relative path — keep the two together when moving a
project.

**`workspace/studio.db`** is SQLite via SQLAlchemy, with three tables: `experiments`, `runs` and
`model_registry`. It is created automatically and is safe to delete if you want a clean slate.

---

## Optional dependencies

The studio starts with only the required packages and disables what it cannot support, naming
the package to install. Check **Settings → Environment** for a live report.

| Package | Unlocks |
|---|---|
| `xgboost`, `lightgbm`, `catboost` | Those gradient-boosting models |
| `tensorflow` | Real CNN / LSTM / GRU / autoencoder architectures |
| `shap` | SHAP summary, dependence and force explanations |
| `imbalanced-learn` | SMOTE, ADASYN and other resamplers |
| `scikit-optimize` | Bayesian hyperparameter optimisation |
| `rasterio` | Multi-band satellite GeoTIFFs with CRS and nodata (**required** for satellite data — Pillow cannot read them) |
| `tifffile` | Plain multi-page TIFF fallback, without georeferencing |
| `opencv-python`, `scikit-image` | SIFT/ORB keypoints, HOG descriptors |
| `reportlab` | PDF export (HTML and notebook still work without it) |
| `pyarrow`, `openpyxl` | Parquet and Excel files |
| `umap-learn` | UMAP dimensionality reduction |
| `skl2onnx` | ONNX model export |

### A note on TensorFlow

TensorFlow does not publish wheels for Python 3.14 yet. On such an interpreter the Deep Learning
tab still works: dense networks train through scikit-learn's `MLP`, and the label says
`[MLP fallback]` so you always know which backend produced a result. The convolutional and
recurrent architectures require real TensorFlow and stay disabled until it is installed. To get
them, use Python 3.11 or 3.12.

---

## Design notes

**No leakage by construction.** Imputers, scalers, encoders, outlier bounds, PCA bases, feature
selectors and resamplers all live inside a scikit-learn `Pipeline`, so cross-validation refits
them per fold. Resampling uses an `imblearn` pipeline, which resamples during `fit` and leaves
`predict` alone. Time-series features use only shifted values, and the split is chronological.

**Threading.** Training, SHAP, permutation importance and slow file loads run on worker threads
that communicate through a queue; the Tk event loop polls it. No widget is ever touched from a
background thread.

**Performance.** Parallelism is disabled below 5,000 rows — joblib worker start-up on Windows
costs seconds and dwarfs the fit itself. Memory profiling samples RSS on a background thread
rather than using `tracemalloc`, which slows estimator code by roughly 4×.

**Reproducibility.** One seed drives Python, NumPy, TensorFlow, every split and every model.
Library versions are recorded with each experiment and compared on project load, warning you when
something has changed underneath a saved result.

---

## Troubleshooting

**"Training failed: the data still contains missing values"** — set a missing-value strategy on
the Preprocessing page, or drop the affected rows.

**"A text column reached the model unencoded"** — choose an encoding on the Preprocessing page,
or add the column to the drop list.

**"This target looks continuous but the task is set to classification"** — switch the task on the
Data page, or bin the target into classes.

**Slow gradient boosting on small data** — expected. Boosting has fixed per-round overhead; on a
few hundred rows a linear model or random forest is both faster and usually just as accurate.

**A scenario reports a suspiciously perfect score** — check for leakage: a column that encodes the
answer (like `rating` in the sentiment scenario) or a same-timestamp value in a forecast.

**The window opens tiny or off-screen** — delete `workspace/settings.json` to reset preferences.
