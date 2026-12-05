"""Group 5 Experiments Blueprint: E1-E4 Thesis Benchmark Table + CSV / LaTeX Exports."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from video_analytics.dashboard.auth import roles_required
from video_analytics.dashboard.extensions import get_container
from video_analytics.evaluation.thesis_export import (
    export_experiments_csv,
    export_experiments_latex,
)

experiments_bp = Blueprint("experiments", __name__)


@experiments_bp.get("/experiments")
@roles_required("Admin", "Operator")
def experiments_view() -> str:
    """E1-E4 Thesis Experiment Comparison Table + CSV / LaTeX Export (read-only for Operator)."""
    container = get_container()
    exp_filter = (request.args.get("experiment") or "").strip() or None
    rows = container.evaluation.list_experiments_summary(experiment_code=exp_filter)
    return render_template(
        "experiments/experiments.html",
        active_nav="experiments",
        experiments=rows,
        exp_filter=exp_filter or "",
    )


@experiments_bp.get("/api/experiments")
@experiments_bp.get("/api/experiments/summary")
@roles_required("Admin", "Operator")
def api_list_experiments() -> Response:
    """Return DB-backed E1-E4 experiment benchmarks (`Operator` read-only / `Admin`)."""
    container = get_container()
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = container.evaluation.list_experiments_summary(experiment_code=exp_code)
    return jsonify({"experiments": rows})


@experiments_bp.get("/api/experiments/export.csv")
@roles_required("Admin", "Operator")
def api_experiments_export_csv() -> Response:
    """Export E1-E4 experiment benchmarks as RFC 4180 CSV (`Operator` / `Admin`)."""
    container = get_container()
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = container.evaluation.list_experiments_summary(experiment_code=exp_code)
    return Response(
        export_experiments_csv(rows),
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="thesis_experiments_e1_e4.csv"',
            "Cache-Control": "no-store",
        },
    )


@experiments_bp.get("/api/experiments/export.tex")
@roles_required("Admin", "Operator")
def api_experiments_export_latex() -> Response:
    """Export E1-E4 experiment benchmarks as booktabs LaTeX table (`Operator` / `Admin`)."""
    container = get_container()
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = container.evaluation.list_experiments_summary(experiment_code=exp_code)
    return Response(
        export_experiments_latex(rows),
        mimetype="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="thesis_experiments_e1_e4.tex"',
            "Cache-Control": "no-store",
        },
    )


@experiments_bp.get("/api/experiments/export")
@roles_required("Admin", "Operator")
def api_experiments_export_dispatch() -> Response:
    """Export E1-E4 experiment benchmarks via `?format=csv|tex` (`Operator` / `Admin`)."""
    fmt = (request.args.get("format") or "csv").strip().lower()
    if fmt in {"tex", "latex"}:
        return api_experiments_export_latex()
    return api_experiments_export_csv()
