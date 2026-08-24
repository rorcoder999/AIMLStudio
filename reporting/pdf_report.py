"""PDF report generation via ReportLab.

Charts are rendered to in-memory PNG buffers and embedded, so a report is a
single self-contained file with no external assets.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import optional
from utils.config import APP_NAME, APP_VERSION, environment_snapshot, human_size
from utils.state import AppState, TrainedRun


class ReportError(Exception):
    """Raised with a user-facing message when a report cannot be produced."""


def build_report(
    state: AppState,
    path: str | Path,
    *,
    run: TrainedRun | None = None,
    include_sections: dict[str, bool] | None = None,
    title: str | None = None,
    author: str = "",
) -> Path:
    """Write a full PDF report for ``run`` (or the best run) to ``path``."""
    if not optional.has("reportlab"):
        raise ReportError(optional.missing_reason("reportlab"))

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    target = run or state.best_run()
    if target is None:
        raise ReportError("Train at least one model before exporting a report.")

    sections = {
        "summary": True, "data": True, "model": True,
        "evaluation": True, "plots": True, "predictions": True, "environment": True,
    }
    sections.update(include_sections or {})

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    heading = ParagraphStyle("H", parent=styles["Heading1"], fontSize=17, spaceAfter=10,
                             textColor=colors.HexColor("#1F4E79"))
    subheading = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=12,
                                spaceAfter=6, textColor=colors.HexColor("#2E75B6"))
    body = ParagraphStyle("B", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("S", parent=styles["BodyText"], fontSize=8, textColor=colors.grey)

    document = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
        title=title or f"{APP_NAME} report", author=author or APP_NAME,
    )

    def table(rows: list[list[Any]], widths: list[float] | None = None, header: bool = True) -> Table:
        data = [[Paragraph(str(cell), body) for cell in row] for row in rows]
        element = Table(data, colWidths=widths, hAlign="LEFT")
        style = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D6E3")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
        ]
        if header:
            style += [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ]
        element.setStyle(TableStyle(style))
        return element

    story: list[Any] = []
    available_width = document.width

    # ------------------------------------------------------------- summary
    story.append(Paragraph(title or f"{APP_NAME} - Experiment Report", heading))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        + (f" by {author}" if author else "")
        + f" &middot; {APP_NAME} v{APP_VERSION}", small))
    story.append(Spacer(1, 10))

    if sections["summary"]:
        metric_name, metric_value = target.primary_metric()
        from evaluation.metrics import format_metric

        story.append(Paragraph("Summary", subheading))
        story.append(table([
            ["Field", "Value"],
            ["Task", target.task.capitalize()],
            ["Dataset", target.dataset_name or "-"],
            ["Best model", target.model_label],
            ["Headline metric", f"{metric_name} = {format_metric(metric_name, metric_value)}"],
            ["Models trained", str(len(state.runs))],
            ["Training time", f"{target.fit_seconds:.2f} s"],
            ["Inference time", f"{target.predict_seconds:.4f} s ({_per_row(target)})"],
            ["Model size", human_size(target.model_bytes)],
            ["Random seed", str(target.seed)],
            ["Scenario", state.scenario or "custom"],
        ], widths=[available_width * 0.32, available_width * 0.68]))

    # ---------------------------------------------------------------- data
    if sections["data"] and state.dataset is not None:
        from dataio.profiler import profile_dataset

        story.append(Paragraph("Dataset", subheading))
        profile = profile_dataset(state.dataset)
        story.append(table([["Property", "Value"]] + [
            [line.split(":", 1)[0], line.split(":", 1)[1].strip()] for line in profile.summary_lines()
        ], widths=[available_width * 0.32, available_width * 0.68]))
        story.append(Spacer(1, 8))

        story.append(Paragraph("Feature statistics (first 18 columns)", body))
        rows = [["Column", "Type", "Missing", "Unique", "Mean", "Std", "Min", "Max"]]
        for column in profile.columns[:18]:
            entry = column.as_row()
            rows.append([entry["Column"][:22], entry["Type"], entry["Missing"], entry["Unique"],
                         entry["Mean"], entry["Std"], entry["Min"], entry["Max"]])
        story.append(table(rows, widths=[available_width * w for w in (0.2, 0.11, 0.13, 0.1, 0.115, 0.115, 0.11, 0.11)]))

        if profile.class_distribution:
            story.append(Spacer(1, 8))
            story.append(Paragraph(
                f"Class distribution (imbalance ratio {profile.imbalance_ratio:.1f}:1)", body))
            story.append(_figure_image(
                _plot(lambda p: p.class_distribution(profile.class_distribution)), available_width, 0.42))

    # --------------------------------------------------------------- model
    if sections["model"]:
        story.append(PageBreak())
        story.append(Paragraph("Model configuration", subheading))
        story.append(table(
            [["Hyperparameter", "Value"]] + [[k, str(v)] for k, v in sorted(target.params.items())],
            widths=[available_width * 0.42, available_width * 0.58],
        ))

        if target.tuning_summary:
            story.append(Spacer(1, 8))
            story.append(Paragraph("Hyperparameter search", body))
            summary = target.tuning_summary
            story.append(table([
                ["Field", "Value"],
                ["Strategy", str(summary.get("strategy"))],
                ["Scoring", str(summary.get("scoring"))],
                ["Candidates evaluated", str(summary.get("n_candidates"))],
                ["Best CV score", f"{summary.get('best_score', float('nan')):.4f}"],
                ["Search time", f"{summary.get('elapsed_seconds', 0):.1f} s"],
                ["Best parameters", str(summary.get("best_params"))],
            ], widths=[available_width * 0.32, available_width * 0.68]))

        story.append(Spacer(1, 8))
        story.append(Paragraph("Preprocessing pipeline", body))
        from preprocessing.pipeline import describe_pipeline

        steps = describe_pipeline(state.preprocessing, state.dataset)
        story.append(table([["#", "Step"]] + [[str(i), s] for i, s in enumerate(steps, 1)],
                           widths=[available_width * 0.07, available_width * 0.93]))

    # ---------------------------------------------------------- evaluation
    if sections["evaluation"]:
        story.append(Paragraph("Evaluation", subheading))
        from evaluation.metrics import format_metric, metric_catalogue

        rows = [["Metric", "Value"]]
        for key, label, higher, _ in metric_catalogue(target.task):
            if key in target.metrics:
                arrow = "higher is better" if higher else "lower is better"
                rows.append([f"{label}  ({arrow})", format_metric(key, target.metrics[key])])
        story.append(table(rows, widths=[available_width * 0.55, available_width * 0.45]))

        if target.cv_scores:
            story.append(Spacer(1, 8))
            story.append(Paragraph("Cross-validation", body))
            cv_rows = [["Metric", "Mean", "Std", "Folds"]]
            for name, values in target.cv_scores.items():
                clean = [v for v in values if v == v]
                if clean:
                    cv_rows.append([name, f"{np.mean(clean):.4f}", f"{np.std(clean):.4f}", str(len(clean))])
            story.append(table(cv_rows, widths=[available_width * w for w in (0.4, 0.2, 0.2, 0.2)]))

        if target.task == "classification" and target.y_test is not None:
            from evaluation.metrics import per_class_report

            story.append(Spacer(1, 8))
            story.append(Paragraph("Per-class breakdown", body))
            report_rows = per_class_report(target.y_test, target.y_pred, labels=target.class_labels or None)
            story.append(table(
                [["Class", "Precision", "Recall", "F1", "Support"]]
                + [[r["Class"], r["Precision"], r["Recall"], r["F1"], str(r["Support"])] for r in report_rows],
                widths=[available_width * w for w in (0.32, 0.17, 0.17, 0.17, 0.17)],
            ))

    # --------------------------------------------------------------- plots
    if sections["plots"]:
        story.append(PageBreak())
        story.append(Paragraph("Charts", subheading))
        for caption, figure in _report_figures(target):
            story.append(Paragraph(caption, body))
            story.append(_figure_image(figure, available_width, 0.55))
            story.append(Spacer(1, 10))

    # --------------------------------------------------------- predictions
    if sections["predictions"] and target.y_pred is not None:
        story.append(Paragraph("Sample predictions (first 20 test rows)", subheading))
        frame = pd.DataFrame({"predicted": pd.Series(target.y_pred).reset_index(drop=True)})
        if target.y_test is not None:
            frame.insert(0, "actual", pd.Series(target.y_test).reset_index(drop=True))
            if target.task == "regression":
                frame["error"] = (frame["actual"].astype(float) - frame["predicted"].astype(float)).round(4)
            else:
                frame["correct"] = np.where(
                    frame["actual"].astype(str) == frame["predicted"].astype(str), "yes", "NO"
                )
        if target.y_proba is not None:
            frame["confidence"] = np.max(target.y_proba, axis=1).round(4)

        head = frame.head(20).round(4) if target.task == "regression" else frame.head(20)
        story.append(table(
            [[str(c) for c in head.columns]] + head.astype(str).values.tolist(),
            widths=[available_width / max(len(head.columns), 1)] * len(head.columns),
        ))

    # --------------------------------------------------------- environment
    if sections["environment"]:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Reproducibility", subheading))
        environment = environment_snapshot()
        libraries = ", ".join(f"{k} {v}" for k, v in sorted(environment["libraries"].items()))
        story.append(table([
            ["Field", "Value"],
            ["Python", environment["python"]],
            ["Platform", f"{environment['platform']} ({environment['machine']})"],
            ["Random seed", str(target.seed)],
            ["Libraries", libraries],
        ], widths=[available_width * 0.22, available_width * 0.78]))

    try:
        document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    except Exception as exc:
        raise ReportError(f"Could not write the PDF: {exc}") from exc
    return path


def _per_row(run: TrainedRun) -> str:
    rows = len(run.X_test) if run.X_test is not None else 0
    if not rows or not run.predict_seconds:
        return "-"
    return f"{run.predict_seconds / rows * 1000:.3f} ms/row"


def _plot(builder):
    from evaluation import plots

    previous = dict(plots._THEME)
    plots.apply_theme("light")          # reports are printed on white paper
    try:
        return builder(plots)
    finally:
        plots._THEME = previous


def _report_figures(run: TrainedRun) -> list[tuple[str, Any]]:
    """The charts to embed, chosen by task and what the run actually recorded."""
    from evaluation import explain
    from evaluation import metrics as metric_utils

    figures: list[tuple[str, Any]] = []

    def add(caption: str, builder) -> None:
        try:
            figures.append((caption, _plot(builder)))
        except Exception:
            pass  # a missing chart must never abort the report

    if run.task == "classification" and run.y_test is not None:
        matrix, classes = metric_utils.confusion(run.y_test, run.y_pred, labels=run.class_labels or None)
        add("Confusion matrix", lambda p: p.confusion_matrix(matrix, classes))
        if run.y_proba is not None:
            add("ROC curve", lambda p: p.roc_curves(run.y_test, run.y_proba, classes))
            add("Precision-recall curve", lambda p: p.precision_recall_curves(run.y_test, run.y_proba, classes))
            add("Calibration", lambda p: p.calibration_plot(run.y_test, run.y_proba, classes))
    elif run.task == "regression" and run.y_test is not None:
        add("Actual vs. predicted", lambda p: p.prediction_scatter(run.y_test, run.y_pred))
        add("Residuals", lambda p: p.residual_plot(run.y_test, run.y_pred))
        add("Q-Q plot of residuals", lambda p: p.qq_plot(run.y_test, run.y_pred))
    elif run.task == "clustering" and run.X_train is not None:
        from preprocessing.pipeline import transform_only

        try:
            points = transform_only(run.estimator, run.X_train)
            add("Cluster assignments", lambda p: p.cluster_scatter(points, run.y_pred))
        except Exception:
            pass

    importance = explain.native_importance(run)
    if importance is not None:
        names, values = importance
        add("Feature importance", lambda p: p.feature_importance(names, values))

    if run.history.get("lc_sizes"):
        add("Learning curve", lambda p: p.learning_curve(run.history))
    if any("loss" in k for k in run.history):
        add("Training curve", lambda p: p.training_curve(run.history))

    return figures


def _figure_image(figure, width: float, height_ratio: float):
    from reportlab.platypus import Image

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=130, facecolor="white", bbox_inches="tight")
    buffer.seek(0)
    return Image(buffer, width=width, height=width * height_ratio, kind="proportional")


def _page_footer(canvas, document) -> None:
    from reportlab.lib import colors

    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(1.8 * 28.35, 1.0 * 28.35, f"{APP_NAME} v{APP_VERSION}")
    canvas.drawRightString(document.pagesize[0] - 1.8 * 28.35, 1.0 * 28.35, f"Page {canvas.getPageNumber()}")
    canvas.restoreState()


def build_comparison_report(state: AppState, path: str | Path, *, title: str | None = None) -> Path:
    """A compact PDF that ranks every run instead of detailing one."""
    if not optional.has("reportlab"):
        raise ReportError(optional.missing_reason("reportlab"))
    if not state.runs:
        raise ReportError("Train at least one model before exporting a comparison.")

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from evaluation.metrics import format_metric, metric_catalogue
    from utils.config import human_size

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    cell = ParagraphStyle("C", parent=styles["BodyText"], fontSize=7.5, leading=9.5)
    document = SimpleDocTemplate(str(path), pagesize=landscape(A4),
                                 leftMargin=1.2 * cm, rightMargin=1.2 * cm,
                                 topMargin=1.2 * cm, bottomMargin=1.2 * cm)

    task = state.runs[0].task
    keys = [k for k, _, _, _ in metric_catalogue(task)][:7]
    header = ["#", "Run", "Model"] + [k for k in keys] + ["Fit (s)", "Size"]

    rows = [header]
    ordered = sorted(state.runs, key=lambda r: r.primary_metric()[1] if r.primary_metric()[1] == r.primary_metric()[1] else -np.inf, reverse=True)
    for position, run in enumerate(ordered, start=1):
        rows.append(
            [str(position), run.name[:28], run.model_label[:22]]
            + [format_metric(k, run.metrics.get(k, float("nan"))) for k in keys]
            + [f"{run.fit_seconds:.2f}", human_size(run.model_bytes)]
        )

    data = [[Paragraph(str(c), cell) for c in row] for row in rows]
    table = Table(data, hAlign="LEFT", repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D6E3")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#DFF0D8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story = [
        Paragraph(title or f"{APP_NAME} - Model Comparison", styles["Heading1"]),
        Paragraph(f"{len(state.runs)} runs &middot; task: {task} &middot; "
                  f"generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["BodyText"]),
        Spacer(1, 10),
        table,
    ]
    document.build(story)
    return path
