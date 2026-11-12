"""REST & MJPEG streaming routes for the Campus Video Analytics Dashboard (`[REQ-CVA-10]`)."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, request

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.auth import login_required, roles_required
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope

api_bp = Blueprint("api", __name__)


@api_bp.get("/video_feed")
@login_required
def video_feed() -> Response:
    """Stream live or standby annotated frames via `multipart/x-mixed-replace` MJPEG."""
    runtime = current_app.extensions["dashboard_runtime"]
    single = request.args.get("single", "").strip() in {"1", "true", "yes"}
    return Response(
        runtime.iter_mjpeg_frames(single_frame=single),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@api_bp.get("/api/stats")
@login_required
def api_stats() -> Response:
    """Return live telemetry snapshot + 3NF per-class and hourly crossing aggregates."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    return jsonify(runtime.build_stats_payload(camera_id=cam_id))


@api_bp.get("/api/events")
@login_required
def api_events() -> Response:
    """Return newest crossing events joined across 3NF tables."""
    runtime = current_app.extensions["dashboard_runtime"]
    limit_raw = request.args.get("limit", "50")
    limit = max(1, min(500, int(limit_raw) if limit_raw.isdigit() else 50))

    with session_scope(runtime.session_factory) as db_session:
        repo = AnalyticsRepository(db_session)
        rows = repo.list_recent_events(limit=limit)

    return jsonify(
        {
            "events": [
                {
                    **row,
                    "event_timestamp": row["event_timestamp"].isoformat(),
                }
                for row in rows
            ]
        }
    )


@api_bp.get("/api/dataset/profile")
@login_required
def api_dataset_profile() -> Response:
    """Return Dataset Studio 6-Point Health Check + 8-Menu Reference JSON (`[REQ-CVA-15]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.load_dataset_studio_context())


@api_bp.get("/api/reports/export.csv")
@login_required
def api_export_csv() -> Response:
    """Export 3NF crossing events as a downloadable UTF-8 CSV report."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    csv_text = runtime.export_events_csv(camera_id=cam_id)
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="campus_traffic_events.csv"',
            "Cache-Control": "no-store",
        },
    )


@api_bp.post("/api/pipeline/start")
@roles_required("Admin", "Operator")
def api_pipeline_start() -> tuple[Response, int] | Response:
    """Start background video processing (`Operator` or `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    data = request.get_json(silent=True) or {}
    video_src = str(data.get("video_source") or "").strip()
    max_frames_raw = data.get("max_frames")
    max_frames = int(max_frames_raw) if max_frames_raw is not None else None

    try:
        result = runtime.start_video_stream(
            video_source=video_src, max_frames=max_frames
        )
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result), 202


@api_bp.post("/api/pipeline/stop")
@roles_required("Admin", "Operator")
def api_pipeline_stop() -> Response:
    """Request clean stop of the active background video worker (`Operator` or `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.stop_video_stream())


@api_bp.post("/api/settings")
@roles_required("Admin", "Operator")
def api_update_settings() -> tuple[Response, int] | Response:
    """Update FP32 detector thresholds and virtual counting line configuration (`Operator` / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        updated = runtime.update_settings(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(updated), 200


@api_bp.post("/api/train")
@roles_required("Admin")
def api_trigger_train() -> tuple[Response, int]:
    """Trigger GTX 1080 FP32 (`amp=False`) model training (`Admin` only; `409` if GPU busy)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}

    scale = str(payload.get("scale", "yolov8s")).strip()
    epochs = int(payload.get("epochs", 50))
    batch = int(payload.get("batch", 8))
    dry_run = bool(payload.get("dry_run", False))
    synchronous = bool(payload.get("synchronous", False))

    try:
        acquired, info = runtime.trigger_training(
            scale=scale,
            epochs=epochs,
            batch=batch,
            dry_run=dry_run,
            synchronous=synchronous,
        )
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    if not acquired:
        return jsonify(info), 409
    return jsonify(info), (200 if synchronous else 202)

