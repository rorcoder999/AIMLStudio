"""SQLite persistence for experiment history and the model registry."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from utils.config import DB_PATH, ensure_directories
from utils.state import TrainedRun


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    """One training session against one dataset."""

    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True)
    name = Column(String(200), nullable=False)
    scenario = Column(String(100))
    task = Column(String(40), nullable=False)
    dataset_name = Column(String(200))
    dataset_path = Column(Text)
    n_rows = Column(Integer, default=0)
    n_features = Column(Integer, default=0)
    target_column = Column(String(200))
    best_model = Column(String(200))
    best_metric_name = Column(String(60))
    best_metric_value = Column(Float)
    n_runs = Column(Integer, default=0)
    seed = Column(Integer, default=42)
    preprocessing_json = Column(Text)
    environment_json = Column(Text)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    runs = relationship("Run", back_populates="experiment", cascade="all, delete-orphan")

    def as_row(self) -> dict[str, Any]:
        from evaluation.metrics import format_metric

        return {
            "ID": self.id,
            "Name": self.name,
            "Task": self.task,
            "Dataset": self.dataset_name or "-",
            "Rows": f"{self.n_rows:,}" if self.n_rows else "-",
            "Features": self.n_features or "-",
            "Best model": self.best_model or "-",
            "Best metric": (
                f"{self.best_metric_name} = {format_metric(self.best_metric_name or '', self.best_metric_value or 0)}"
                if self.best_metric_name
                else "-"
            ),
            "Runs": self.n_runs,
            "Created": self.created_at.strftime("%Y-%m-%d %H:%M") if self.created_at else "-",
        }


class Run(Base):
    """One trained model inside an experiment."""

    __tablename__ = "runs"

    id = Column(Integer, primary_key=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"))
    run_uid = Column(String(40), index=True)
    name = Column(String(200))
    model_key = Column(String(100))
    model_label = Column(String(200))
    task = Column(String(40))
    params_json = Column(Text)
    metrics_json = Column(Text)
    cv_scores_json = Column(Text)
    tuning_json = Column(Text)
    primary_metric_name = Column(String(60))
    primary_metric_value = Column(Float)
    fit_seconds = Column(Float, default=0.0)
    predict_seconds = Column(Float, default=0.0)
    model_bytes = Column(Integer, default=0)
    peak_memory_mb = Column(Float, default=0.0)
    n_rows = Column(Integer, default=0)
    n_features = Column(Integer, default=0)
    seed = Column(Integer, default=42)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiment = relationship("Experiment", back_populates="runs")

    def as_row(self) -> dict[str, Any]:
        from evaluation.metrics import format_metric
        from utils.config import human_size

        return {
            "ID": self.id,
            "Run": self.name,
            "Model": self.model_label,
            "Task": self.task,
            "Metric": f"{self.primary_metric_name} = "
                      f"{format_metric(self.primary_metric_name or '', self.primary_metric_value or 0)}",
            "Fit time": f"{self.fit_seconds:.2f}s",
            "Size": human_size(self.model_bytes or 0),
            "Created": self.created_at.strftime("%Y-%m-%d %H:%M") if self.created_at else "-",
        }


class RegisteredModel(Base):
    """A serialized model on disk plus the metadata needed to reuse it."""

    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True)
    run_uid = Column(String(40), index=True)
    name = Column(String(200), nullable=False)
    model_key = Column(String(100))
    model_label = Column(String(200))
    task = Column(String(40))
    file_path = Column(Text, nullable=False)
    file_format = Column(String(20), default="pkl")
    file_bytes = Column(Integer, default=0)
    params_json = Column(Text)
    metrics_json = Column(Text)
    feature_names_json = Column(Text)
    class_labels_json = Column(Text)
    dataset_name = Column(String(200))
    environment_json = Column(Text)
    is_favourite = Column(Boolean, default=False)
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def as_row(self) -> dict[str, Any]:
        from utils.config import human_size

        metrics = json.loads(self.metrics_json or "{}")
        headline = next(
            (f"{k} = {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))), "-"
        )
        return {
            "ID": self.id,
            "Name": self.name,
            "Model": self.model_label or "-",
            "Task": self.task or "-",
            "Format": self.file_format,
            "Size": human_size(self.file_bytes or 0),
            "Metric": headline,
            "Dataset": self.dataset_name or "-",
            "Saved": self.created_at.strftime("%Y-%m-%d %H:%M") if self.created_at else "-",
        }


class Database:
    """Thin wrapper around the SQLAlchemy engine used throughout the studio."""

    def __init__(self, path: str | None = None) -> None:
        ensure_directories()
        self.path = str(path or DB_PATH)
        self.engine = create_engine(f"sqlite:///{self.path}", future=True)
        self._sessionmaker = sessionmaker(bind=self.engine, future=True)
        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        """Release the connection pool so the .db file is not locked on Windows."""
        self.engine.dispose()

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._sessionmaker()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ------------------------------------------------------------ experiments
    def create_experiment(
        self,
        *,
        name: str,
        task: str,
        dataset_name: str = "",
        dataset_path: str | None = None,
        n_rows: int = 0,
        n_features: int = 0,
        target_column: str | None = None,
        scenario: str | None = None,
        seed: int = 42,
        preprocessing: dict[str, Any] | None = None,
        notes: str = "",
    ) -> int:
        from utils.config import environment_snapshot

        with self.session() as session:
            experiment = Experiment(
                name=name,
                task=task,
                dataset_name=dataset_name,
                dataset_path=dataset_path,
                n_rows=n_rows,
                n_features=n_features,
                target_column=target_column,
                scenario=scenario,
                seed=seed,
                preprocessing_json=json.dumps(preprocessing or {}, default=str),
                environment_json=json.dumps(environment_snapshot(), default=str),
                notes=notes,
            )
            session.add(experiment)
            session.flush()
            return int(experiment.id)

    def add_run(self, experiment_id: int | None, run: TrainedRun, *, n_rows: int = 0) -> int:
        """Record a completed run and refresh its experiment's best-model summary."""
        metric_name, metric_value = run.primary_metric()
        with self.session() as session:
            row = Run(
                experiment_id=experiment_id,
                run_uid=run.run_id,
                name=run.name,
                model_key=run.model_key,
                model_label=run.model_label,
                task=run.task,
                params_json=json.dumps(run.to_dict()["params"], default=str),
                metrics_json=json.dumps(run.to_dict()["metrics"], default=str),
                cv_scores_json=json.dumps(run.to_dict()["cv_scores"], default=str),
                tuning_json=json.dumps(run.to_dict()["tuning_summary"], default=str),
                primary_metric_name=metric_name,
                primary_metric_value=None if metric_value != metric_value else metric_value,
                fit_seconds=run.fit_seconds,
                predict_seconds=run.predict_seconds,
                model_bytes=run.model_bytes,
                peak_memory_mb=run.peak_memory_mb,
                n_rows=n_rows or (len(run.X_train) + len(run.X_test) if run.X_train is not None and run.X_test is not None else 0),
                n_features=len(run.feature_names),
                seed=run.seed,
                notes=run.notes,
            )
            session.add(row)
            session.flush()
            if experiment_id is not None:
                self._refresh_experiment(session, experiment_id)
            return int(row.id)

    def _refresh_experiment(self, session: Session, experiment_id: int) -> None:
        from evaluation.metrics import LOWER_IS_BETTER

        experiment = session.get(Experiment, experiment_id)
        if experiment is None:
            return
        runs = [r for r in experiment.runs if r.primary_metric_value is not None]
        experiment.n_runs = len(experiment.runs)
        if not runs:
            return
        best = min(runs, key=lambda r: r.primary_metric_value) if (
            runs[0].primary_metric_name in LOWER_IS_BETTER
        ) else max(runs, key=lambda r: r.primary_metric_value)
        experiment.best_model = best.model_label
        experiment.best_metric_name = best.primary_metric_name
        experiment.best_metric_value = best.primary_metric_value

    def list_experiments(self, *, limit: int = 200) -> list[Experiment]:
        with self.session() as session:
            rows = session.scalars(
                select(Experiment).order_by(Experiment.created_at.desc()).limit(limit)
            ).all()
            for row in rows:
                session.expunge(row)
            return list(rows)

    def list_runs(self, experiment_id: int | None = None, *, limit: int = 500) -> list[Run]:
        with self.session() as session:
            statement = select(Run).order_by(Run.created_at.desc()).limit(limit)
            if experiment_id is not None:
                statement = statement.where(Run.experiment_id == experiment_id)
            rows = session.scalars(statement).all()
            for row in rows:
                session.expunge(row)
            return list(rows)

    def delete_experiment(self, experiment_id: int) -> None:
        with self.session() as session:
            experiment = session.get(Experiment, experiment_id)
            if experiment is not None:
                session.delete(experiment)

    # --------------------------------------------------------- model registry
    def register_model(
        self,
        *,
        name: str,
        file_path: str,
        file_format: str,
        file_bytes: int,
        run: TrainedRun | None = None,
        dataset_name: str = "",
        notes: str = "",
    ) -> int:
        from utils.config import environment_snapshot

        with self.session() as session:
            entry = RegisteredModel(
                run_uid=run.run_id if run else None,
                name=name,
                model_key=run.model_key if run else None,
                model_label=run.model_label if run else None,
                task=run.task if run else None,
                file_path=file_path,
                file_format=file_format,
                file_bytes=file_bytes,
                params_json=json.dumps(run.to_dict()["params"], default=str) if run else "{}",
                metrics_json=json.dumps(run.to_dict()["metrics"], default=str) if run else "{}",
                feature_names_json=json.dumps(list(run.feature_names), default=str) if run else "[]",
                class_labels_json=json.dumps(run.to_dict()["class_labels"], default=str) if run else "[]",
                dataset_name=dataset_name or (run.dataset_name if run else ""),
                environment_json=json.dumps(environment_snapshot(), default=str),
                notes=notes,
            )
            session.add(entry)
            session.flush()
            return int(entry.id)

    def list_models(self, *, task: str | None = None, limit: int = 300) -> list[RegisteredModel]:
        with self.session() as session:
            statement = select(RegisteredModel).order_by(RegisteredModel.created_at.desc()).limit(limit)
            if task:
                statement = statement.where(RegisteredModel.task == task)
            rows = session.scalars(statement).all()
            for row in rows:
                session.expunge(row)
            return list(rows)

    def delete_model(self, model_id: int, *, remove_file: bool = False) -> None:
        from pathlib import Path

        with self.session() as session:
            entry = session.get(RegisteredModel, model_id)
            if entry is None:
                return
            if remove_file:
                try:
                    Path(entry.file_path).unlink(missing_ok=True)
                except OSError:
                    pass
            session.delete(entry)

    # -------------------------------------------------------------- analytics
    def warmstart_history(self, task: str | None = None) -> list[dict[str, Any]]:
        """Past runs in the shape :func:`training.tuning.warmstart_suggestion` expects."""
        with self.session() as session:
            statement = select(Run).where(Run.primary_metric_value.isnot(None))
            if task:
                statement = statement.where(Run.task == task)
            return [
                {
                    "name": row.name,
                    "model_key": row.model_key,
                    "params": json.loads(row.params_json or "{}"),
                    "best_metric": row.primary_metric_value,
                    "n_rows": row.n_rows or 0,
                    "n_features": row.n_features or 0,
                }
                for row in session.scalars(statement).all()
            ]

    def statistics(self) -> dict[str, Any]:
        with self.session() as session:
            return {
                "experiments": int(session.scalar(select(func.count(Experiment.id))) or 0),
                "runs": int(session.scalar(select(func.count(Run.id))) or 0),
                "registered_models": int(session.scalar(select(func.count(RegisteredModel.id))) or 0),
                "best_ever": session.scalar(
                    select(func.max(Run.primary_metric_value)).where(Run.task == "classification")
                ),
            }


_DATABASE: Database | None = None


def get_database() -> Database:
    """Process-wide database handle, created on first use."""
    global _DATABASE
    if _DATABASE is None:
        _DATABASE = Database()
    return _DATABASE
