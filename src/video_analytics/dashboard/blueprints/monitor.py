"""Group 1 Monitor Blueprint: Overview, Live Gate MJPEG, Events Audit, and Traffic Reports."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from video_analytics.common.config import ConfigValidationError, EXPECTED_CAMPUS_CLASSES
from video_analytics.dashboard.auth import login_required, roles_required
from video_analytics.dashboard.errors import ResourceNotFoundError, sanitize_error_message
from video_analytics.dashboard.extensions import get_container
from video_analytics.dashboard.schemas import query_int, query_opt_int, read_json_object

monitor_bp = Blueprint("monitor", __name__)


def _render_unified_live_monitor(*, active_nav: str) -> str:
    container = get_container()
    stats = container.pipeline.build_stats_payload(include_hourly=False)
    clips = container.sessions.list_available_clips()
    monitor_sources = container.pipeline.list_monitor_sources()
    selected_clip = (request.args.get("clip") or "").strip()
    active_source_uri = (
        selected_clip
        or str(stats.get("source_uri") or "").strip()
        or (monitor_sources[0]["source_uri"] if monitor_sources else "")
    )
    initial_line = container.pipeline.get_counting_line_for_source(
        source_uri=active_source_uri or None
    )
    return render_template(
        "monitor/live.html",
        active_nav=active_nav,
        view_mode="live",
        stats=stats,
        available_clips=clips,
        monitor_sources=monitor_sources,
        selected_clip=selected_clip,
        initial_line=initial_line,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@monitor_bp.get("/")
@login_required
def live_dashboard() -> str:
    """Unified Live Monitor view (`[REQ-015-01]`, `[REQ-015-02]`)."""
    return _render_unified_live_monitor(active_nav="live")


@monitor_bp.get("/monitor/live")
@monitor_bp.get("/live")
@login_required
def monitor_live_view() -> str:
    """Unified Live Monitor view (`/live` and `/monitor/live` routes)."""
    return _render_unified_live_monitor(active_nav="monitor_live")


@monitor_bp.get("/monitor/events")
@monitor_bp.get("/events")
@login_required
def monitor_events_view() -> str:
    """Filtered, paginated crossing events audit stream (`[REQ-008-03]`)."""
    container = get_container()
    events_init = container.monitor.query_events_page(page=1, per_page=25)
    return render_template(
        "monitor/monitor_events.html",
        active_nav="monitor_events",
        events_init=events_init,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@monitor_bp.get("/reports")
@login_required
def reports_view() -> str:
    """Historical Peak-Hour & Per-Class Chart.js Analytics + CSV Export view (`[REQ-008-04]`)."""
    container = get_container()
    report = container.monitor.build_reports_summary(time_range="all")
    return render_template(
        "monitor/reports.html",
        active_nav="reports",
        stats=report,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@monitor_bp.get("/healthz")
def healthz() -> tuple[Response, int]:
    """Unauthenticated lightweight readiness probe for Docker & load balancers (`[REQ-011-07]`)."""
    container = get_container()
    ok, payload = container.admin.check_readiness()
    return jsonify(payload), (200 if ok else 503)


@monitor_bp.get("/video_feed")
@login_required
def video_feed() -> Response:
    """Stream live or standby annotated frames via `multipart/x-mixed-replace` MJPEG."""
    container = get_container()
    single = request.args.get("single", "").strip() in {"1", "true", "yes"}
    return Response(
        container.pipeline.iter_mjpeg_frames(single_frame=single),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@monitor_bp.get("/api/stats")
@login_required
def api_stats() -> Response:
    """Return live telemetry snapshot + 3NF per-class and optional hourly crossing aggregates."""
    container = get_container()
    cam_id = query_opt_int("camera_id")
    inc_hourly_raw = (request.args.get("include_hourly") or "1").strip().lower()
    include_hourly = inc_hourly_raw not in {"0", "false", "no"}
    return jsonify(
        container.pipeline.build_stats_payload(
            camera_id=cam_id, include_hourly=include_hourly
        )
    )


@monitor_bp.get("/api/events")
@login_required
def api_events() -> Response:
    """Return filtered, paginated crossing events joined across 3NF tables (`[REQ-008-03]`)."""
    container = get_container()
    cam_id = query_opt_int("camera_id")
    page = query_int("page", 1, minimum=1)
    max_per = 500 if "limit" in request.args and "per_page" not in request.args else 100
    per_page_raw = request.args.get("per_page") or request.args.get("limit") or "50"
    per_page = max(
        1, min(max_per, int(per_page_raw) if per_page_raw.isdigit() else 50)
    )
    data = container.monitor.query_events_page(
        camera_id=cam_id,
        class_name=(request.args.get("class_name") or "").strip() or None,
        direction=(request.args.get("direction") or "").strip() or None,
        time_range=(request.args.get("range") or "").strip() or None,
        start_time=(request.args.get("start_time") or "").strip() or None,
        end_time=(request.args.get("end_time") or "").strip() or None,
        q=(request.args.get("q") or "").strip() or None,
        page=page,
        per_page=per_page,
    )
    return jsonify(data)


@monitor_bp.get("/api/reports/summary")
@login_required
def api_reports_summary() -> Response:
    """Return time-range filtered Traffic Reports KPIs, hourly buckets, and modal share."""
    container = get_container()
    cam_id = query_opt_int("camera_id")
    return jsonify(
        container.monitor.build_reports_summary(
            camera_id=cam_id,
            time_range=(request.args.get("range") or "all").strip(),
            start_time=(request.args.get("start_time") or "").strip() or None,
            end_time=(request.args.get("end_time") or "").strip() or None,
        )
    )


@monitor_bp.get("/api/reports/export.csv")
@login_required
def api_export_csv() -> Response:
    """Export filtered 3NF crossing events as a formula-safe downloadable UTF-8 CSV report."""
    container = get_container()
    cam_id = query_opt_int("camera_id")
    csv_text = container.monitor.export_events_csv(
        camera_id=cam_id,
        class_name=(request.args.get("class_name") or "").strip() or None,
        direction=(request.args.get("direction") or "").strip() or None,
        time_range=(request.args.get("range") or "").strip() or None,
        start_time=(request.args.get("start_time") or "").strip() or None,
        end_time=(request.args.get("end_time") or "").strip() or None,
        q=(request.args.get("q") or "").strip() or None,
    )
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="campus_traffic_events.csv"',
            "Cache-Control": "no-store",
        },
    )


@monitor_bp.get("/api/monitor/sources")
@login_required
def api_monitor_sources() -> Response:
    """List all configured RTSP cameras (masked of credentials) and raw recorded clips (`[REQ-015-02]`)."""
    container = get_container()
    return jsonify({"sources": container.pipeline.list_monitor_sources()})


@monitor_bp.get("/api/monitor/source-preview")
@login_required
def api_monitor_source_preview() -> tuple[Response, int] | Response:
    """Serve fast preview JPEG for a selected camera or recorded clip (`[REQ-015-02]`)."""
    container = get_container()
    src = (request.args.get("source") or request.args.get("path") or "").strip()
    try:
        jpeg = container.pipeline.get_source_preview_jpeg(src)
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@monitor_bp.post("/api/monitor/cameras")
@roles_required("Admin", "Operator")
def api_register_monitor_camera() -> tuple[Response, int]:
    """Register an RTSP or Clip camera with a default gate counting line (`[REQ-015-02]`)."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.pipeline.register_monitor_camera(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 201
