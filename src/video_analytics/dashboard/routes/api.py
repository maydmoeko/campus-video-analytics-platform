"""REST & MJPEG streaming routes for the Campus Video Analytics Dashboard (`[REQ-CVA-10]`)."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, request, send_file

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
    profile = str(payload.get("profile", "campus_lighting")).strip()
    dry_run = bool(payload.get("dry_run", False))
    synchronous = bool(payload.get("synchronous", False))

    try:
        acquired, info = runtime.trigger_training(
            scale=scale,
            epochs=epochs,
            batch=batch,
            profile=profile,
            dry_run=dry_run,
            synchronous=synchronous,
        )
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    if not acquired:
        return jsonify(info), 409
    return jsonify(info), (200 if synchronous else 202)


@api_bp.get("/api/annotate/frames")
@roles_required("Admin")
def api_annotate_list_frames() -> Response:
    """List extracted Campus6 frames, `.txt` box drafts, and lighting/shadow tags (`Admin` only)."""
    from video_analytics.dataset.annotator import VALID_ANNOTATION_CONDITIONS

    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(
        {
            "frames": runtime.annotator.list_frames(),
            "conditions": list(VALID_ANNOTATION_CONDITIONS),
        }
    )


@api_bp.get("/api/annotate/image/<string:image_name>")
@roles_required("Admin")
def api_annotate_get_image(image_name: str) -> tuple[Response, int] | Response:
    """Serve an extracted Campus6 frame image for the HTML5 Canvas Annotator (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    try:
        img_path = runtime.annotator.resolve_image_file(image_name)
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    return send_file(img_path)


@api_bp.post("/api/annotate/extract")
@roles_required("Admin")
def api_annotate_extract() -> tuple[Response, int] | Response:
    """Sample frames from a recorded CCTV `.mp4` clip at camera `FPS` stride (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.annotator.extract_clip_batch(
            str(payload.get("video_path") or ""),
            native_fps=(
                float(payload["native_fps"])
                if payload.get("native_fps") not in (None, "")
                else runtime.lifecycle_config.fps_profile.native_fps
            ),
            sample_fps=float(
                payload.get("sample_fps")
                or runtime.lifecycle_config.fps_profile.sample_fps
            ),
            camera_prefix=str(payload.get("camera_prefix") or "gateA"),
            condition=str(payload.get("condition") or "day"),
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    runtime.vault.invalidate_cache()
    return jsonify(res), 200


@api_bp.post("/api/annotate/auto-label")
@roles_required("Admin")
def api_annotate_auto_label() -> tuple[Response, int] | Response:
    """Run COCO pretrained YOLOv8 (`n`/`s`/`m`) auto-labeling in FP32 (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    images = payload.get("images")
    if not isinstance(images, list):
        return jsonify({"error": "'images' must be a list of filenames."}), 400
    model_scale = str(
        payload.get("model_scale")
        or runtime.lifecycle_config.model_routing.pre_annotation_model
    )
    conf_thr = float(payload.get("conf_threshold", 0.25))
    try:
        res = runtime.annotator.auto_label_frames(
            [str(x) for x in images],
            model_scale=model_scale,
            conf_threshold=conf_thr,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.post("/api/annotate/save")
@roles_required("Admin")
def api_annotate_save() -> tuple[Response, int] | Response:
    """Save normalized YOLO `.txt` boxes, lighting/glare tags, or hard-negative status (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    boxes = payload.get("boxes")
    if not isinstance(boxes, list):
        return jsonify({"error": "'boxes' must be a list."}), 400
    try:
        res = runtime.annotator.save_frame_annotations(
            str(payload.get("image_name") or ""),
            boxes=boxes,
            condition=str(payload.get("condition") or "day"),
            is_hard_negative=bool(payload.get("is_hard_negative", False)),
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    runtime.vault.invalidate_cache()
    return jsonify(res), 200


@api_bp.post("/api/annotate/finalize")
@roles_required("Admin")
def api_annotate_finalize() -> tuple[Response, int] | Response:
    """Rebuild leakage-free `train/val/test` splits and 6-point health report (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    try:
        res = runtime.annotator.finalize_splits_and_profile()
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    runtime.vault.invalidate_cache()
    return jsonify(res), 200


@api_bp.post("/api/annotate/capture-source")
@roles_required("Admin")
def api_annotate_capture_source() -> tuple[Response, int] | Response:
    """Sample frames from `webcam:N`, `rtsp://`, `http(s)://` phone stream, or video (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.annotator.capture_source_frames(
            str(payload.get("source_uri") or ""),
            sample_fps=float(
                payload.get("sample_fps")
                or runtime.lifecycle_config.fps_profile.sample_fps
            ),
            max_frames=int(payload.get("max_frames") or 15),
            camera_prefix=str(payload.get("camera_prefix") or "gateA"),
            condition=str(payload.get("condition") or "day"),
            allow_loopback_http=runtime.allow_loopback_http,
        )
    except (ConfigValidationError, FileNotFoundError, RuntimeError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    runtime.vault.invalidate_cache()
    return jsonify(res), 200


@api_bp.get("/api/vault/assets")
@roles_required("Admin")
def api_vault_list_assets() -> tuple[Response, int] | Response:
    """List paginated project Data Vault items across 6 categories (`Admin` only, `[REQ-CVA-22]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    category = (request.args.get("category") or "raw_videos").strip()
    page_raw = request.args.get("page", "1")
    per_page_raw = request.args.get("per_page", "24")
    q = (request.args.get("q") or "").strip()
    page = int(page_raw) if page_raw.isdigit() else 1
    per_page = int(per_page_raw) if per_page_raw.isdigit() else 24
    try:
        data = runtime.list_vault_assets(
            category, page=page, per_page=per_page, q=q
        )
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(data), 200


@api_bp.get("/api/vault/media")
@roles_required("Admin")
def api_vault_stream_media() -> tuple[Response, int] | Response:
    """Stream allowlisted `data/` video or image with HTTP 206 Range support (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    rel_path = (request.args.get("path") or "").strip()
    try:
        media_path = runtime.vault.resolve_media_file(rel_path)
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    return send_file(media_path, conditional=True)


@api_bp.post("/api/media/upload")
@roles_required("Admin")
def api_media_upload() -> tuple[Response, int] | Response:
    """Upload & OpenCV-verify a local video into `data/raw/uploads/<YYYY-MM-DD>/` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    file_obj = request.files.get("video") or request.files.get("file")
    if file_obj is None or not file_obj.filename:
        return jsonify({"error": "No video file provided in multipart upload."}), 400
    try:
        saved = runtime.vault.save_uploaded_video(
            file_obj.stream,
            file_obj.filename,
            max_bytes=runtime.max_upload_bytes,
        )
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(saved), 201


@api_bp.get("/api/models/routing")
@roles_required("Admin")
def api_get_model_routing() -> Response:
    """Return 4-slot YOLOv8 routing & CCTV FPS/photometric lifecycle settings (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.get_model_routing_context())


@api_bp.post("/api/models/routing")
@roles_required("Admin")
def api_post_model_routing() -> tuple[Response, int] | Response:
    """Update 4-slot YOLOv8 routing & promote certified detector to live CCTV (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        updated = runtime.update_model_routing(payload)
    except (ConfigValidationError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(updated), 200


@api_bp.post("/api/evaluate/run")
@roles_required("Admin")
def api_run_testing_gates() -> tuple[Response, int] | Response:
    """Execute the 4-Gate Testing Suite (`T1..T4`) for a candidate detector (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    if not runtime.training_lock.acquire(blocking=False):
        return (
            jsonify(
                {
                    "status": "busy",
                    "error": "GTX 1080 GPU is currently busy with another job.",
                }
            ),
            409,
        )
    try:
        report = runtime.run_testing_gates(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        runtime.training_lock.release()
    return jsonify(report), 200

