"""Deep learning models with a pluggable backend.

When TensorFlow/Keras is installed the studio builds real Keras graphs (dense
nets, CNNs, LSTM/GRU, 1D-CNN, autoencoders) and streams per-epoch metrics into
the live training chart.  When it is not, the dense architectures fall back to
scikit-learn's ``MLP`` so the Deep Learning tab still trains something real --
the label in the UI always says which backend is actually running.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder

from models.registry import ModelSpec, ParamSpec, register, _parse_layers, _seed
from utils import optional


def backend_name() -> str:
    return "TensorFlow/Keras" if optional.has("tensorflow") else "scikit-learn MLP (fallback)"


def keras_available() -> bool:
    return optional.has("tensorflow")


# ------------------------------------------------------------ Keras estimators
class _KerasBase(BaseEstimator):
    """Minimal scikit-learn adapter around a compiled Keras model.

    Only what a ``Pipeline`` needs is implemented: ``get_params``/``set_params``
    come from ``BaseEstimator``, and the graph is built lazily in ``fit`` once the
    input shape is known.
    """

    def __init__(
        self,
        architecture: str = "dense",
        hidden_layers: str = "128,64",
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 32,
        activation: str = "relu",
        early_stopping: bool = True,
        patience: int = 10,
        validation_split: float = 0.15,
        filters: int = 32,
        kernel_size: int = 3,
        units: int = 64,
        bidirectional: bool = False,
        timesteps: int = 10,
        random_state: int = 42,
        use_gpu: bool = False,
        on_epoch: Callable[[int, dict[str, float]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.architecture = architecture
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_split = validation_split
        self.filters = filters
        self.kernel_size = kernel_size
        self.units = units
        self.bidirectional = bidirectional
        self.timesteps = timesteps
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.on_epoch = on_epoch
        self.should_stop = should_stop

    # -- graph construction -------------------------------------------------
    def _import_tf(self):
        tf = optional.require("tensorflow")
        tf.keras.utils.set_random_seed(int(self.random_state))
        if not self.use_gpu:
            try:
                tf.config.set_visible_devices([], "GPU")
            except Exception:
                pass
        return tf

    def _reshape(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Reshape flat feature rows into the layout the architecture expects."""
        X = np.asarray(X, dtype=np.float32)
        if self.architecture == "dense" or X.ndim > 2:
            return X
        n_features = X.shape[1]
        if self.architecture == "cnn":
            side, channels = _square_geometry(n_features)
            if side == 0:
                return X  # not image-shaped; the builder falls back to dense
            return X.reshape(-1, side, side, channels)
        if self.architecture in {"lstm", "gru", "cnn1d"}:
            steps = max(1, min(int(self.timesteps), n_features))
            while n_features % steps and steps > 1:
                steps -= 1
            return X.reshape(-1, steps, n_features // steps)
        return X

    def _build(self, tf, input_shape: tuple[int, ...], n_outputs: int):
        layers = tf.keras.layers
        model = tf.keras.Sequential(name=f"{self.architecture}_net")
        model.add(layers.Input(shape=input_shape))

        if self.architecture == "cnn" and len(input_shape) == 3:
            for block in range(2):
                model.add(layers.Conv2D(self.filters * (2**block), self.kernel_size,
                                        padding="same", activation=self.activation))
                model.add(layers.MaxPooling2D(2, padding="same"))
            model.add(layers.Flatten())
        elif self.architecture == "cnn1d" and len(input_shape) == 2:
            model.add(layers.Conv1D(self.filters, self.kernel_size, padding="same",
                                    activation=self.activation))
            model.add(layers.MaxPooling1D(2, padding="same"))
            model.add(layers.Conv1D(self.filters * 2, self.kernel_size, padding="same",
                                    activation=self.activation))
            model.add(layers.GlobalAveragePooling1D())
        elif self.architecture in {"lstm", "gru"} and len(input_shape) == 2:
            cell = layers.LSTM if self.architecture == "lstm" else layers.GRU
            recurrent = cell(self.units, return_sequences=False)
            model.add(layers.Bidirectional(recurrent) if self.bidirectional else recurrent)
        elif self.architecture == "autoencoder":
            sizes = _parse_layers(self.hidden_layers)
            for size in sizes:
                model.add(layers.Dense(size, activation=self.activation))
            for size in reversed(sizes[:-1]):
                model.add(layers.Dense(size, activation=self.activation))
        else:
            if len(input_shape) > 1:
                model.add(layers.Flatten())

        if self.architecture != "autoencoder":
            for size in _parse_layers(self.hidden_layers):
                model.add(layers.Dense(size, activation=self.activation))
                if self.dropout > 0:
                    model.add(layers.Dropout(self.dropout))

        model.add(layers.Dense(n_outputs, activation=self._output_activation(n_outputs)))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=self._loss(n_outputs),
            metrics=self._metrics(),
        )
        return model

    def _output_activation(self, n_outputs: int) -> str | None:
        raise NotImplementedError

    def _loss(self, n_outputs: int) -> str:
        raise NotImplementedError

    def _metrics(self) -> list[str]:
        raise NotImplementedError

    # -- training -----------------------------------------------------------
    def _fit_keras(self, X, y, n_outputs: int):  # noqa: N803
        tf = self._import_tf()
        X = self._reshape(X)
        self.model_ = self._build(tf, X.shape[1:], n_outputs)

        callbacks = []
        if self.early_stopping and self.validation_split > 0:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=int(self.patience), restore_best_weights=True
                )
            )
            callbacks.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=max(2, int(self.patience) // 2), min_lr=1e-6
                )
            )
        if self.on_epoch is not None or self.should_stop is not None:
            callbacks.append(_ProgressCallback(tf, self.on_epoch, self.should_stop))

        history = self.model_.fit(
            X,
            y,
            epochs=int(self.epochs),
            batch_size=int(self.batch_size),
            validation_split=float(self.validation_split) if len(X) > 20 else 0.0,
            callbacks=callbacks,
            verbose=0,
        )
        self.history_ = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        return self


class KerasClassifier(_KerasBase, ClassifierMixin):
    def _output_activation(self, n_outputs: int) -> str:
        return "sigmoid" if n_outputs == 1 else "softmax"

    def _loss(self, n_outputs: int) -> str:
        return "binary_crossentropy" if n_outputs == 1 else "sparse_categorical_crossentropy"

    def _metrics(self) -> list[str]:
        return ["accuracy"]

    def fit(self, X, y):  # noqa: N803
        self._label_encoder = LabelEncoder()
        encoded = self._label_encoder.fit_transform(np.asarray(y).ravel())
        self.classes_ = self._label_encoder.classes_
        n_classes = len(self.classes_)
        return self._fit_keras(X, encoded, 1 if n_classes == 2 else n_classes)

    def predict_proba(self, X):  # noqa: N803
        raw = self.model_.predict(self._reshape(X), verbose=0)
        if raw.shape[1] == 1:
            positive = raw.ravel()
            return np.column_stack([1 - positive, positive])
        return raw

    def predict(self, X):  # noqa: N803
        indices = np.argmax(self.predict_proba(X), axis=1)
        return self._label_encoder.inverse_transform(indices)


class KerasRegressor(_KerasBase, RegressorMixin):
    def _output_activation(self, n_outputs: int) -> None:
        return None

    def _loss(self, n_outputs: int) -> str:
        return "mse"

    def _metrics(self) -> list[str]:
        return ["mae"]

    def fit(self, X, y):  # noqa: N803
        targets = np.asarray(y, dtype=np.float32)
        n_outputs = 1 if targets.ndim == 1 else targets.shape[1]
        return self._fit_keras(X, targets, n_outputs)

    def predict(self, X):  # noqa: N803
        raw = self.model_.predict(self._reshape(X), verbose=0)
        return raw.ravel() if raw.shape[1] == 1 else raw


def _ProgressCallback(tf, on_epoch, should_stop):  # noqa: N802 - factory, needs tf at runtime
    class _Callback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if on_epoch is not None:
                on_epoch(int(epoch) + 1, {k: float(v) for k, v in (logs or {}).items()})
            if should_stop is not None and should_stop():
                self.model.stop_training = True

    return _Callback()


def _square_geometry(n_features: int) -> tuple[int, int]:
    side = int(round(np.sqrt(n_features)))
    if side * side == n_features:
        return side, 1
    side = int(round(np.sqrt(n_features / 3)))
    if side * side * 3 == n_features:
        return side, 3
    return 0, 0


# ------------------------------------------------------------------ registration
_DENSE_PARAMS = [
    ParamSpec("hidden_layers", "Hidden layers", "choice", "128,64",
              choices=["64", "128,64", "256,128", "256,128,64", "512,256,128"],
              help="Comma-separated neuron counts."),
    ParamSpec("dropout", "Dropout", "float", 0.2, 0.0, 0.7, step=0.05),
    ParamSpec("learning_rate", "Learning rate", "float", 1e-3, 1e-5, 0.1, log_scale=True),
    ParamSpec("epochs", "Epochs", "int", 50, 1, 500),
    ParamSpec("batch_size", "Batch size", "choice", 32, choices=[16, 32, 64, 128, 256]),
    ParamSpec("activation", "Activation", "choice", "relu", choices=["relu", "tanh", "elu", "selu"]),
    ParamSpec("early_stopping", "Early stopping", "bool", True),
    ParamSpec("patience", "Patience", "int", 10, 1, 50, advanced=True),
]

_CNN_PARAMS = _DENSE_PARAMS + [
    ParamSpec("filters", "Base filters", "int", 32, 8, 256, step=8),
    ParamSpec("kernel_size", "Kernel size", "int", 3, 2, 7),
]

_RNN_PARAMS = _DENSE_PARAMS + [
    ParamSpec("units", "Recurrent units", "int", 64, 8, 512, step=8),
    ParamSpec("timesteps", "Timesteps", "int", 10, 1, 200),
    ParamSpec("bidirectional", "Bidirectional", "bool", False),
]


def _deep_builder(architecture: str, is_classifier: bool):
    def build(p: dict[str, Any], c: dict[str, Any]):
        common = dict(
            architecture=architecture,
            random_state=_seed(c),
            use_gpu=bool(c.get("use_gpu")),
            on_epoch=c.get("on_epoch"),
            should_stop=c.get("should_stop"),
            **{k: v for k, v in p.items()},
        )
        if keras_available():
            return (KerasClassifier if is_classifier else KerasRegressor)(**common)
        return _sklearn_fallback(p, c, is_classifier)

    return build


def _sklearn_fallback(p: dict[str, Any], c: dict[str, Any], is_classifier: bool):
    """Dense-equivalent network using scikit-learn, for installs without TensorFlow."""
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    kwargs = dict(
        hidden_layer_sizes=_parse_layers(p.get("hidden_layers", "128,64")),
        activation=p.get("activation", "relu") if p.get("activation") in {"relu", "tanh", "logistic"} else "relu",
        learning_rate_init=float(p.get("learning_rate", 1e-3)),
        max_iter=int(p.get("epochs", 50)) * 4,
        batch_size=int(p.get("batch_size", 32)),
        early_stopping=bool(p.get("early_stopping", True)),
        n_iter_no_change=int(p.get("patience", 10)),
        alpha=float(p.get("dropout", 0.2)) * 1e-3,     # dropout has no MLP analogue; use L2
        random_state=_seed(c),
    )
    return MLPClassifier(**kwargs) if is_classifier else MLPRegressor(**kwargs)


_ARCHITECTURES = [
    ("dense", "Dense Network", _DENSE_PARAMS, None,
     "Fully connected feed-forward network for tabular data."),
    ("cnn", "CNN (2-D images)", _CNN_PARAMS, "tensorflow",
     "Convolutional network. Expects square image features (e.g. 64x64 flattened)."),
    ("cnn1d", "1-D CNN (sequences)", _CNN_PARAMS + [ParamSpec("timesteps", "Timesteps", "int", 10, 1, 200)],
     "tensorflow", "Temporal convolutions over a sliding window of lag features."),
    ("lstm", "LSTM", _RNN_PARAMS, "tensorflow",
     "Long short-term memory network for sequences and time series."),
    ("gru", "GRU", _RNN_PARAMS, "tensorflow",
     "Gated recurrent unit; lighter and often as accurate as an LSTM."),
    ("autoencoder", "Autoencoder head", _DENSE_PARAMS, "tensorflow",
     "Bottleneck encoder-decoder with a supervised head on top."),
]

for _arch, _label, _params, _requires, _description in _ARCHITECTURES:
    _suffix = "" if _requires else f"  [{'Keras' if keras_available() else 'MLP fallback'}]"
    for _task, _is_clf in (("classification", True), ("regression", False)):
        register(
            ModelSpec(
                key=f"keras_{_arch}_{'classifier' if _is_clf else 'regressor'}",
                label=f"{_label}{_suffix}",
                task=_task,
                family="Deep Learning",
                builder=_deep_builder(_arch, _is_clf),
                params=list(_params),
                requires=_requires,
                supports_proba=_is_clf,
                supports_early_stopping=True,
                speed="slow",
                tunable=["hidden_layers", "learning_rate", "dropout", "epochs"],
                description=_description,
            )
        )


def deep_models(task: str) -> list[ModelSpec]:
    """Every Deep Learning model registered for ``task``."""
    from models.registry import models_for_task

    return [m for m in models_for_task(task) if m.family == "Deep Learning"]
