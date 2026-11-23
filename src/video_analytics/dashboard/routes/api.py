"""REST & MJPEG streaming routes for the Campus Video Analytics Dashboard (`[REQ-CVA-10]`)."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, g, jsonify, request, send_file

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.auth import login_required, roles_required
from video_analytics.evaluation.thesis_export import (
    export_experiments_csv,
    export_experiments_latex,
)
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
    """Return live telemetry snapshot + 3NF per-class and optional hourly crossing aggregates."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    inc_hourly_raw = (request.args.get("include_hourly") or "1").strip().lower()
    include_hourly = inc_hourly_raw not in {"0", "false", "no"}
    return jsonify(
        runtime.build_stats_payload(
            camera_id=cam_id, include_hourly=include_hourly
        )
    )


@api_bp.get("/api/events")
@login_required
def api_events() -> Response:
    """Return filtered, paginated crossing events joined across 3NF tables (`[REQ-008-03]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    page_raw = request.args.get("page", "1")
    per_page_raw = request.args.get("per_page") or request.args.get("limit") or "50"
    page = max(1, int(page_raw) if page_raw.isdigit() else 1)
    max_per = 500 if "limit" in request.args and "per_page" not in request.args else 100
    per_page = max(1, min(max_per, int(per_page_raw) if per_page_raw.isdigit() else 50))
    data = runtime.query_events_page(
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


@api_bp.get("/api/reports/summary")
@login_required
def api_reports_summary() -> Response:
    """Return time-range filtered Traffic Reports KPIs, hourly buckets, and modal share (`[REQ-008-04]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    return jsonify(
        runtime.build_reports_summary(
            camera_id=cam_id,
            time_range=(request.args.get("range") or "all").strip(),
            start_time=(request.args.get("start_time") or "").strip() or None,
            end_time=(request.args.get("end_time") or "").strip() or None,
        )
    )


@api_bp.get("/api/dataset/profile")
@roles_required("Admin")
def api_dataset_profile() -> Response:
    """Return Dataset Studio 6-Point Health Check + 8-Menu Reference JSON (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.load_dataset_studio_context())


@api_bp.get("/api/reports/export.csv")
@login_required
def api_export_csv() -> Response:
    """Export filtered 3NF crossing events as a formula-safe downloadable UTF-8 CSV report."""
    runtime = current_app.extensions["dashboard_runtime"]
    cam_id_raw = request.args.get("camera_id")
    cam_id = int(cam_id_raw) if cam_id_raw and cam_id_raw.isdigit() else None
    csv_text = runtime.export_events_csv(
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
@roles_required("Admin")
def api_update_settings() -> tuple[Response, int] | Response:
    """Update FP32 detector thresholds and virtual counting line configuration (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        updated = runtime.update_settings(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(updated), 200


@api_bp.post("/api/train")
@api_bp.post("/api/training/jobs")
@roles_required("Admin")
def api_trigger_train() -> tuple[Response, int]:
    """Trigger GTX 1080 FP32 (`amp=False`) model training (`Admin` only; `409` if GPU busy)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}

    scale = str(payload.get("scale", "yolov8s")).strip()
    epochs = int(payload.get("epochs", 50))
    imgsz = int(payload.get("imgsz", 640))
    batch = int(payload.get("batch", 8))
    seed = int(payload.get("seed", 42))
    rect = bool(payload.get("rect", True))
    profile = str(payload.get("profile", "campus_lighting")).strip()
    precision = str(payload.get("precision", "auto")).strip().lower()
    dataset_id = (
        int(payload["dataset_id"])
        if payload.get("dataset_id") not in (None, "")
        else None
    )
    base_model_id = (
        int(payload["base_model_id"])
        if payload.get("base_model_id") not in (None, "")
        else None
    )
    created_by = int(g.current_user.user_id) if getattr(g, "current_user", None) else None
    dry_run = bool(payload.get("dry_run", False))
    synchronous = bool(payload.get("synchronous", False))

    try:
        acquired, info = runtime.trigger_training(
            scale=scale,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            seed=seed,
            rect=rect,
            profile=profile,
            precision=precision,
            dataset_id=dataset_id,
            base_model_id=base_model_id,
            created_by=created_by,
            dry_run=dry_run,
            synchronous=synchronous,
        )
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    if not acquired:
        code = 409 if info.get("status") == "busy" else 400
        return jsonify(info), code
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
def api_annotate_save() -> tuple[Response, int]:
    """Interactive browser box-drawing save is retired per ADR-0003 (`410 Gone`; use CVAT ZIP import)."""
    return (
        jsonify(
            {
                "error": (
                    "Interactive in-app box-drawing editor retired per ADR-0003. "
                    "Export task bundle to local CVAT and upload reviewed YOLO .zip via "
                    "/api/annotation-tasks/<task_id>/import-cvat."
                ),
                "cvat_required": True,
            }
        ),
        410,
    )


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
    tier = (request.args.get("tier") or "all").strip()
    page = int(page_raw) if page_raw.isdigit() else 1
    per_page = int(per_page_raw) if per_page_raw.isdigit() else 24
    try:
        data = runtime.list_vault_assets(
            category, page=page, per_page=per_page, q=q, tier=tier
        )
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(data), 200


@api_bp.get("/api/vault/thumb")
@roles_required("Admin")
def api_vault_thumb() -> tuple[Response, int] | Response:
    """Serve disk-cached 320px JPEG video poster or resized image thumbnail (`Admin` only, `[REQ-007-02]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    rel_path = (request.args.get("path") or "").strip()
    w_raw = (request.args.get("w") or "320").strip()
    max_w = int(w_raw) if w_raw.isdigit() else 320
    try:
        thumb_path = runtime.vault.get_or_create_thumbnail(rel_path, max_width=max_w)
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500
    resp = send_file(thumb_path, mimetype="image/jpeg", conditional=True)
    resp.headers["Cache-Control"] = "private, max-age=86400"
    return resp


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
    resp = send_file(media_path, conditional=True)
    if media_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        resp.headers["Cache-Control"] = "private, max-age=300"
    return resp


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
@api_bp.post("/api/evaluations/run")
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


# ------------------------------------------------------------------
# SPEC-005 Domain 2: Sessions, Datasets & CVAT Bridge APIs (Admin only)
# ------------------------------------------------------------------
@api_bp.get("/api/data/sessions")
@roles_required("Admin")
def api_list_data_sessions() -> Response:
    """List Domain 2 `VideoSession` + `VideoClip` inventory (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify({"sessions": runtime.list_video_sessions_and_clips()})


@api_bp.post("/api/data/sessions")
@roles_required("Admin")
def api_register_data_session() -> tuple[Response, int]:
    """Register a `VideoSession` and optional OpenCV-probed `VideoClip` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.register_video_session_and_clip(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 201


@api_bp.post("/api/data/sessions/scan")
@roles_required("Admin")
def api_scan_raw_clips_into_sessions() -> tuple[Response, int]:
    """Idempotently scan & register unindexed `data/raw/` clips grouped by folder (`Admin` only, `[REQ-007-01]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.scan_and_register_raw_clips(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.get("/api/datasets")
@roles_required("Admin")
def api_list_datasets() -> Response:
    """List all Domain 2 `Dataset` versions (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify({"datasets": runtime.list_datasets()})


@api_bp.post("/api/datasets")
@roles_required("Admin")
def api_create_dataset() -> tuple[Response, int]:
    """Create a mutable `draft` `Dataset` version (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    created_by = int(g.current_user.user_id) if getattr(g, "current_user", None) else None
    try:
        res = runtime.create_dataset_version(payload, created_by=created_by)
    except (ConfigValidationError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 201


@api_bp.post("/api/datasets/<int:dataset_id>/split")
@roles_required("Admin")
def api_split_dataset(dataset_id: int) -> tuple[Response, int]:
    """Assign leakage-free session splits (`train`/`val`/`test`) to a draft Dataset (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.assign_dataset_splits(dataset_id, payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.post("/api/datasets/<int:dataset_id>/freeze")
@roles_required("Admin")
def api_freeze_dataset(dataset_id: int) -> tuple[Response, int]:
    """Validate anti-leakage + dHash <= 4 and freeze Dataset into immutable snapshot (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.freeze_dataset_record(dataset_id, payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.get("/api/annotation-tasks")
@roles_required("Admin")
def api_list_annotation_tasks() -> Response:
    """List Domain 2 CVAT `AnnotationTask` records and QA telemetry (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(
        {
            "tasks": runtime.list_annotation_tasks(),
            "cvat_base_url": runtime.lifecycle_config.annotation_cvat.cvat_url,
            "cvat_enabled": bool(runtime.lifecycle_config.annotation_cvat.cvat_url),
        }
    )


@api_bp.post("/api/annotation-tasks")
@roles_required("Admin")
def api_create_annotation_task() -> tuple[Response, int]:
    """Create a Domain 2 `AnnotationTask` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.create_annotation_task_record(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 201


@api_bp.post("/api/annotation-tasks/<int:task_id>/prelabel")
@roles_required("Admin")
def api_prelabel_annotation_task(task_id: int) -> tuple[Response, int]:
    """Run offline COCO/SAHI pre-labeling on `task_id` (`test` blocked, `Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.prelabel_annotation_task(task_id, payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.get("/api/annotation-tasks/<int:task_id>/export-cvat")
@roles_required("Admin")
def api_export_annotation_task_cvat(task_id: int) -> tuple[Response, int] | Response:
    """Download Ultralytics YOLO 1.0 ZIP bundle for local CVAT upload (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    images_param = (request.args.get("images") or "").strip()
    images = [s.strip() for s in images_param.split(",") if s.strip()] if images_param else None
    try:
        zip_path = runtime.export_annotation_task_cvat_zip(task_id, images=images)
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return send_file(zip_path, as_attachment=True, download_name=zip_path.name)


@api_bp.post("/api/annotation-tasks/<int:task_id>/import-cvat")
@roles_required("Admin")
def api_import_annotation_task_cvat(task_id: int) -> tuple[Response, int]:
    """Import reviewed CVAT YOLO ZIP through 4 validation gates + Hungarian QA (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    up_file = request.files.get("file") or request.files.get("zip")
    zip_bytes = up_file.read() if up_file is not None else None
    payload = request.get_json(silent=True) or {}
    zip_rel = str(payload.get("zip_path") or "").strip() or None
    try:
        res = runtime.import_annotation_task_cvat_zip(
            task_id, zip_bytes=zip_bytes, zip_rel_path=zip_rel
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


# ------------------------------------------------------------------
# SPEC-005 Domain 3: Training Jobs & Model Registry APIs (Admin only)
# ------------------------------------------------------------------
@api_bp.get("/api/training/jobs")
@roles_required("Admin")
def api_list_training_jobs() -> Response:
    """List isolated Domain 3 `TrainingJob` records and live training state (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(
        {
            "jobs": runtime.list_training_jobs(),
            "training_state": runtime.get_training_state(),
        }
    )


@api_bp.get("/api/training/jobs/<int:job_id>/curves")
@roles_required("Admin")
def api_training_job_curves(job_id: int) -> tuple[Response, int]:
    """Return Ultralytics `results.csv` loss & mAP curves for `job_id` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    try:
        curves = runtime.get_training_curves(job_id)
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(curves), 200


@api_bp.get("/api/training/jobs/<int:job_id>/log")
@roles_required("Admin")
def api_training_job_log(job_id: int) -> tuple[Response, int]:
    """Return bounded trailing `train.log` lines (`<= 400`) for `job_id` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    raw_tail = (request.args.get("tail") or "200").strip()
    tail = int(raw_tail) if raw_tail.isdigit() else 200
    try:
        payload = runtime.get_training_log(job_id, tail=tail)
    except ConfigValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(payload), 200


@api_bp.post("/api/training/jobs/<int:job_id>/cancel")
@roles_required("Admin")
def api_cancel_training_job(job_id: int) -> tuple[Response, int]:
    """Terminate an active running training job cleanly and release GPU lock (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    try:
        res = runtime.cancel_training_job(job_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409
    return jsonify(res), 200


@api_bp.get("/api/models/versions")
@roles_required("Admin")
def api_list_model_versions() -> Response:
    """List registered `ModelVersion` checkpoints with SHA-256 & dataset provenance (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify({"models": runtime.list_model_versions()})


# ------------------------------------------------------------------
# SPEC-005 Group 4 & 5: Pipeline (`Operator`/`Admin`) & Experiments (`Operator` read / `Admin`)
# ------------------------------------------------------------------
@api_bp.get("/api/pipeline/runs")
@roles_required("Admin", "Operator")
def api_list_pipeline_runs() -> Response:
    """List recent live/offline `PipelineRun` records (`Operator` / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify({"runs": runtime.list_pipeline_runs()})


@api_bp.route("/api/pipeline/lines", methods=["POST", "PUT"])
@roles_required("Admin", "Operator")
def api_update_pipeline_lines() -> tuple[Response, int]:
    """Update virtual gate counting line coordinates & IN direction (`Operator` / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.update_counting_lines(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 200


@api_bp.get("/api/experiments")
@api_bp.get("/api/experiments/summary")
@roles_required("Admin", "Operator")
def api_list_experiments() -> Response:
    """Return DB-backed E1-E4 experiment benchmarks (`Operator` read-only / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = runtime.list_experiments_summary(experiment_code=exp_code)
    return jsonify({"experiments": rows})


@api_bp.get("/api/experiments/export.csv")
@roles_required("Admin", "Operator")
def api_experiments_export_csv() -> Response:
    """Export E1-E4 experiment benchmarks as RFC 4180 CSV (`Operator` / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = runtime.list_experiments_summary(experiment_code=exp_code)
    return Response(
        export_experiments_csv(rows),
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="thesis_experiments_e1_e4.csv"',
            "Cache-Control": "no-store",
        },
    )


@api_bp.get("/api/experiments/export.tex")
@roles_required("Admin", "Operator")
def api_experiments_export_latex() -> Response:
    """Export E1-E4 experiment benchmarks as booktabs LaTeX table (`Operator` / `Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    exp_code = (request.args.get("experiment") or "").strip() or None
    rows = runtime.list_experiments_summary(experiment_code=exp_code)
    return Response(
        export_experiments_latex(rows),
        mimetype="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="thesis_experiments_e1_e4.tex"',
            "Cache-Control": "no-store",
        },
    )


@api_bp.get("/api/experiments/export")
@roles_required("Admin", "Operator")
def api_experiments_export_dispatch() -> Response:
    """Export E1-E4 experiment benchmarks via `?format=csv|tex` (`Operator` / `Admin`)."""
    fmt = (request.args.get("format") or "csv").strip().lower()
    if fmt in {"tex", "latex"}:
        return api_experiments_export_latex()
    return api_experiments_export_csv()


# ------------------------------------------------------------------
# SPEC-005 Group 6: Admin Users & System Health (`Admin` only)
# ------------------------------------------------------------------
@api_bp.get("/api/admin/users")
@roles_required("Admin")
def api_admin_list_users() -> Response:
    """List RBAC users, lockouts, and login telemetry (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.list_users_and_roles())


@api_bp.post("/api/admin/users")
@roles_required("Admin")
def api_admin_create_user() -> tuple[Response, int]:
    """Create or update an RBAC user account (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    payload = request.get_json(silent=True) or {}
    try:
        res = runtime.create_rbac_user(payload)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 201


@api_bp.post("/api/admin/users/<int:user_id>/unlock")
@roles_required("Admin")
def api_admin_unlock_user(user_id: int) -> tuple[Response, int]:
    """Clear HTTP 429 lockout on `user_id` (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    try:
        res = runtime.unlock_user_account(user_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(res), 200


@api_bp.get("/api/admin/health")
@roles_required("Admin")
def api_admin_health() -> Response:
    """Return GPU, DB, CVAT, and disk health telemetry (`Admin` only)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.get_system_health())


@api_bp.get("/api/system/hardware")
@login_required
def api_system_hardware() -> Response:
    """Return dynamically detected host GPU, CPU, RAM, and recommended ML precision profile."""
    runtime = current_app.extensions["dashboard_runtime"]
    return jsonify(runtime.get_host_hardware_summary())

