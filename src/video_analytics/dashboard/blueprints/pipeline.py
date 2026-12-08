"""Group 4 Pipeline Blueprint: Stream Control, Runs Inventory, Counting Lines & Sources."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.auth import login_required, roles_required
from video_analytics.dashboard.errors import sanitize_error_message
from video_analytics.dashboard.extensions import get_container
from video_analytics.dashboard.schemas import parse_int, query_opt_int, read_json_object

pipeline_bp = Blueprint("pipeline", __name__)


@pipeline_bp.get("/pipeline/runs")
@roles_required("Admin", "Operator")
def pipeline_runs_view() -> str:
    """Operator/Admin Pipeline Runs & Stream Control view."""
    container = get_container()
    return render_template(
        "pipeline/pipeline.html",
        active_nav="pipeline_runs",
        subtab="runs",
        runs=container.pipeline.list_pipeline_runs(),
        available_clips=container.sessions.list_available_clips(),
        cfg=container.routing.load_settings_context(),
    )


@pipeline_bp.get("/pipeline/lines")
@roles_required("Admin", "Operator")
def pipeline_lines_view() -> str:
    """Operator/Admin Virtual Counting Lines Calibration view."""
    container = get_container()
    return render_template(
        "pipeline/pipeline.html",
        active_nav="pipeline_lines",
        subtab="lines",
        runs=[],
        available_clips=container.sessions.list_available_clips(),
        cfg=container.routing.load_settings_context(),
    )


@pipeline_bp.get("/pipeline/sources")
@roles_required("Admin", "Operator")
def pipeline_sources_view() -> str:
    """Operator/Admin Camera & Stream Sources view."""
    container = get_container()
    return render_template(
        "pipeline/pipeline.html",
        active_nav="pipeline_sources",
        subtab="sources",
        runs=[],
        available_clips=container.sessions.list_available_clips(),
        cfg=container.routing.load_settings_context(),
    )


@pipeline_bp.get("/api/pipeline/runs")
@roles_required("Admin", "Operator")
def api_list_pipeline_runs() -> Response:
    """List recent live/offline `PipelineRun` records (`Operator` / `Admin`)."""
    container = get_container()
    return jsonify({"runs": container.pipeline.list_pipeline_runs()})


@pipeline_bp.post("/api/pipeline/start")
@roles_required("Admin", "Operator")
def api_pipeline_start() -> tuple[Response, int]:
    """Start background video processing (`Operator` or `Admin`)."""
    container = get_container()
    data = read_json_object()
    video_src = str(data.get("video_source") or "").strip()
    max_frames = parse_int(data, "max_frames", allow_none=True, minimum=1)
    camera_id = parse_int(data, "camera_id", allow_none=True, minimum=1)

    try:
        result = container.pipeline.start_video_stream(
            video_source=video_src,
            max_frames=max_frames,
            camera_id=camera_id,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(result), 202


@pipeline_bp.post("/api/pipeline/stop")
@roles_required("Admin", "Operator")
def api_pipeline_stop() -> Response:
    """Request clean stop of the active background video worker (`Operator` or `Admin`)."""
    container = get_container()
    return jsonify(container.pipeline.stop_video_stream())


@pipeline_bp.get("/api/pipeline/lines")
@login_required
def api_get_pipeline_lines() -> tuple[Response, int]:
    """Return effective counting line (`camera` default or `clip` override) for `source_uri` (`[REQ-015-09]`)."""
    container = get_container()
    source_uri = (
        request.args.get("source_uri") or request.args.get("source") or ""
    ).strip() or None
    camera_id = query_opt_int("camera_id")
    return (
        jsonify(
            container.pipeline.get_counting_line_for_source(
                source_uri=source_uri,
                camera_id=camera_id,
            )
        ),
        200,
    )


@pipeline_bp.route("/api/pipeline/lines", methods=["POST", "PUT"])
@roles_required("Admin", "Operator")
def api_update_pipeline_lines() -> tuple[Response, int]:
    """Update virtual gate counting line coordinates & IN direction (`Operator` / `Admin`)."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.pipeline.update_counting_lines(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200
