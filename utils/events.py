"""A tiny synchronous publish/subscribe bus used to keep UI pages in sync.

Pages subscribe to topics such as ``dataset.loaded`` or ``run.finished`` and
refresh themselves; no page needs a direct reference to any other page.
"""

from __future__ import annotations

import traceback
from collections import defaultdict
from typing import Any, Callable

Listener = Callable[..., None]


class EventBus:
    def __init__(self) -> None:
        self._listeners: dict[str, list[Listener]] = defaultdict(list)

    def subscribe(self, topic: str, listener: Listener) -> Callable[[], None]:
        self._listeners[topic].append(listener)
        return lambda: self.unsubscribe(topic, listener)

    def unsubscribe(self, topic: str, listener: Listener) -> None:
        if listener in self._listeners.get(topic, []):
            self._listeners[topic].remove(listener)

    def publish(self, topic: str, **payload: Any) -> None:
        """Notify every listener.  A failing listener never blocks the others."""
        for listener in list(self._listeners.get(topic, [])):
            try:
                listener(**payload)
            except Exception:  # pragma: no cover - defensive UI guard
                traceback.print_exc()


# Topic names, kept as constants so typos surface immediately.
DATASET_LOADED = "dataset.loaded"
DATASET_CLEARED = "dataset.cleared"
TARGET_CHANGED = "target.changed"
PREPROCESSING_CHANGED = "preprocessing.changed"
MODEL_SELECTED = "model.selected"
RUN_STARTED = "run.started"
RUN_PROGRESS = "run.progress"
RUN_FINISHED = "run.finished"
RUN_FAILED = "run.failed"
RUNS_CHANGED = "runs.changed"
STATUS = "status.message"
PROJECT_LOADED = "project.loaded"
NAVIGATE = "ui.navigate"
THEME_CHANGED = "ui.theme"
