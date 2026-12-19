"""Group 2 Data Studio Blueprint: Sessions, Data Vault, Datasets, and CVAT Annotation Bridge."""

from __future__ import annotations

from flask import Blueprint, Response, g, jsonify, render_template, request, send_file
import yaml

from video_analytics.common.config import ConfigValidationError, EXPECTED_CAMPUS_CLASSES
from video_analytics.dashboard.auth import roles_required
from video_analytics.dashboard.errors import (
    ResourceNotFoundError,
    sanitize_error_message,
)
from video_analytics.dashboard.extensions import get_container
from video_analytics.dashboard.schemas import (
    parse_bool,
    parse_float,
    parse_int,
    query_int,
    read_json_object,
)
from video_analytics.dataset.annotator import VALID_ANNOTATION_CONDITIONS
from video_analytics.dataset.count_events import (
    list_count_event_summaries,
    validate_and_import_count_events,
)
from video_analytics.dataset.explorer import ExplorerMediaDecodeError

data_studio_bp = Blueprint("data_studio", __name__)


@data_studio_bp.get("/data/sessions")
@data_studio_bp.get("/data/videos")
@roles_required("Admin")
def data_sessions_view() -> str:
    """Admin-only Recording Sessions & Clip Inventory (`/data/sessions`)."""
    container = get_container()
    return render_template(
        "data_studio/sessions.html",
        active_nav="sessions",
        sessions=container.sessions.list_video_sessions_and_clips(),
        available_clips=container.sessions.list_available_clips(),
        unregistered_clips=container.sessions.list_unregistered_raw_clips(),
        conditions=VALID_ANNOTATION_CONDITIONS,
        routing_ctx=container.routing.get_model_routing_context(),
    )


@data_studio_bp.get("/vault")
@roles_required("Admin")
def vault_view() -> str:
    """Admin-only Unified Project Data & Model Vault (`/vault`, `[REQ-CVA-22]`)."""
    container = get_container()
    cat = (request.args.get("category") or "raw_videos").strip()
    try:
        vault_init = container.datasets.list_vault_assets(cat, page=1, per_page=24)
    except Exception:
        vault_init = container.datasets.list_vault_assets(
            "raw_videos", page=1, per_page=24
        )
    return render_template(
        "data_studio/vault.html",
        active_nav="vault",
        vault_init=vault_init,
    )


@data_studio_bp.get("/annotate")
@data_studio_bp.get("/data/annotation")
@roles_required("Admin")
def annotate_studio_view() -> str:
    """Admin-only Frames & Auto-Label Studio (`Source Clip` extraction, COCO auto-label, interactive box save & splits)."""
    container = get_container()
    selected_clip = (request.args.get("clip") or "").strip()
    available_clips = container.sessions.list_available_clips()
    sessions = container.sessions.list_video_sessions_and_clips()
    db_clips_by_path = {
        str(c.get("file_path") or "").replace("\\", "/"): c
        for s in sessions
        for c in s.get("clips", [])
        if c.get("file_path")
    }
    clip_catalog = container.annotator.build_source_clip_catalog(
        available_clips,
        db_clips_by_path=db_clips_by_path,
    )
    routing_ctx = container.routing.get_model_routing_context()
    weights_dir = container.ctx.paths.weights_dir
    cached_scales = [
        sc
        for sc in ("yolov8s", "yolov8m", "yolov8n")
        if (weights_dir / f"{sc}.pt").is_file()
    ]
    cfg_scale = str(routing_ctx.get("pre_annotation_model") or "yolov8s")
    preferred_auto_scale = (
        cfg_scale
        if cfg_scale in cached_scales
        else (cached_scales[0] if cached_scales else cfg_scale)
    )
    return render_template(
        "data_studio/annotate.html",
        active_nav="annotate",
        available_clips=available_clips,
        clip_catalog=clip_catalog,
        selected_clip=selected_clip,
        frames=container.annotator.list_frames(),
        tasks=container.cvat.list_annotation_tasks(),
        sessions=sessions,
        datasets=container.datasets.list_datasets(),
        cvat_cfg=container.lifecycle_config.annotation_cvat,
        routing_ctx=routing_ctx,
        cached_scales=cached_scales,
        preferred_auto_scale=preferred_auto_scale,
        conditions=VALID_ANNOTATION_CONDITIONS,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@data_studio_bp.get("/dataset")
@data_studio_bp.get("/data/datasets")
@roles_required("Admin")
def dataset_studio_view() -> str:
    """Admin-only Dataset Studio: Versions, Leakage Checks, Freeze & Health Check."""
    container = get_container()
    studio = container.datasets.load_dataset_studio_context()
    return render_template(
        "data_studio/dataset.html",
        active_nav="dataset",
        studio=studio,
        datasets=container.datasets.list_datasets(),
        sessions=container.sessions.list_video_sessions_and_clips(),
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@data_studio_bp.get("/api/dataset/profile")
@roles_required("Admin")
def api_dataset_profile() -> Response:
    """Return Dataset Studio 6-Point Health Check + 8-Menu Reference JSON."""
    container = get_container()
    return jsonify(container.datasets.load_dataset_studio_context())


@data_studio_bp.get("/api/annotate/frames")
@roles_required("Admin")
def api_annotate_list_frames() -> Response:
    """List extracted Campus6 frames, `.txt` box drafts, and lighting/shadow tags."""
    container = get_container()
    return jsonify(
        {
            "frames": container.annotator.list_frames(),
            "conditions": list(VALID_ANNOTATION_CONDITIONS),
        }
    )


@data_studio_bp.get("/api/annotate/image/<string:image_name>")
@roles_required("Admin")
def api_annotate_get_image(image_name: str) -> Response:
    """Serve an extracted Campus6 frame image for QA Frame Preview."""
    container = get_container()
    try:
        img_path = container.annotator.resolve_image_file(image_name)
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    return send_file(img_path)


@data_studio_bp.get("/api/annotate/clip-info")
@roles_required("Admin")
def api_annotate_clip_info() -> tuple[Response, int]:
    """Probe a `Source Clip` header for real FPS, resolution, duration, and extracted frame count (`[REQ-015-04]`)."""
    container = get_container()
    video_path = (
        request.args.get("video_path") or request.args.get("path") or ""
    ).strip()
    try:
        info = container.annotator.probe_clip_info(video_path)
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(info), 200


@data_studio_bp.post("/api/annotate/extract")
@roles_required("Admin")
def api_annotate_extract() -> tuple[Response, int]:
    """Sample frames from one or more `Source Clip` `.mp4` files using real probed clip FPS (`[REQ-015-04]`)."""
    container = get_container()
    payload = read_json_object()
    native_fps = parse_float(
        payload,
        "native_fps",
        default=None,
        allow_none=True,
    )
    sample_fps = parse_float(
        payload,
        "sample_fps",
        default=container.lifecycle_config.fps_profile.sample_fps,
    )
    assert sample_fps is not None
    eff_native = float(native_fps) if native_fps is not None else None
    cam_prefix = str(payload.get("camera_prefix") or "gateA")
    cond = str(payload.get("condition") or "day")
    raw_lighting = payload.get("lighting_bucket")
    lighting_bucket = (
        str(raw_lighting).strip()
        if raw_lighting is not None and str(raw_lighting).strip()
        else None
    )
    time_of_day_subtag = str(payload.get("time_of_day_subtag") or "")
    raw_video_paths = payload.get("video_paths")
    try:
        if isinstance(raw_video_paths, list) and raw_video_paths:
            res = container.annotator.extract_clips_batch(
                [str(p) for p in raw_video_paths],
                native_fps=eff_native,
                sample_fps=float(sample_fps),
                camera_prefix=cam_prefix,
                condition=cond,
                lighting_bucket=lighting_bucket,
                time_of_day_subtag=time_of_day_subtag,
            )
        else:
            res = container.annotator.extract_clip_batch(
                str(payload.get("video_path") or ""),
                native_fps=eff_native,
                sample_fps=float(sample_fps),
                camera_prefix=cam_prefix,
                condition=cond,
                lighting_bucket=lighting_bucket,
                time_of_day_subtag=time_of_day_subtag,
            )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.post("/api/annotate/auto-label")
@roles_required("Admin")
def api_annotate_auto_label() -> tuple[Response, int]:
    """Run COCO pretrained YOLOv8 (`n`/`s`/`m`) auto-labeling in FP32 (`[REQ-015-05]`)."""
    container = get_container()
    payload = read_json_object()
    images = payload.get("images")
    if not isinstance(images, list):
        return jsonify({"error": "'images' must be a list of filenames."}), 400
    model_scale = str(
        payload.get("model_scale")
        or container.lifecycle_config.model_routing.pre_annotation_model
    )
    conf_thr = parse_float(payload, "conf_threshold", default=0.25)
    persist = parse_bool(payload, "persist", default=False)
    assert conf_thr is not None and persist is not None
    try:
        res = container.annotator.auto_label_frames(
            [str(x) for x in images],
            model_scale=model_scale,
            conf_threshold=float(conf_thr),
            persist=bool(persist),
        )
    except (
        ConfigValidationError,
        FileNotFoundError,
        ModuleNotFoundError,
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    if persist:
        container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.post("/api/annotate/import-yolo-zip")
@roles_required("Admin")
def api_annotate_import_yolo_zip() -> tuple[Response, int]:
    """Stream & import a standard YOLO `.txt`/`.zip` archive directly into `campus6/labels/` (`[REQ-012-05]`)."""
    container = get_container()
    up_file = request.files.get("file") or request.files.get("zip")
    if up_file is None or not up_file.filename:
        return jsonify({"error": "Provide a YOLO .zip file upload."}), 400
    raw_rev = request.form.get("mark_reviewed")
    mark_reviewed = (
        True
        if raw_rev is None
        else str(raw_rev).strip().lower() not in {"0", "false", "no", "off"}
    )
    try:
        res = container.annotator.import_direct_yolo_zip(
            zip_stream=up_file.stream,
            max_upload_bytes=container.ctx.max_upload_bytes,
            mark_reviewed=mark_reviewed,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.post("/api/annotate/save")
@roles_required("Admin")
def api_annotate_save() -> tuple[Response, int]:
    """Persist human-reviewed normalized YOLO `.txt` boxes or Empty (`0`-box) frame annotation (`[REQ-015-07]`)."""
    container = get_container()
    payload = read_json_object()
    image_name = str(payload.get("image_name") or "").strip()
    boxes = payload.get("boxes")
    if not image_name:
        return jsonify({"error": "'image_name' is required."}), 400
    if not isinstance(boxes, list):
        return jsonify({"error": "'boxes' must be a list of bounding boxes."}), 400
    is_hard_neg = parse_bool(payload, "is_hard_negative", default=(len(boxes) == 0))
    condition = (
        str(payload["condition"]).strip()
        if payload.get("condition") is not None
        else None
    )
    try:
        res = container.annotator.save_frame_annotations(
            image_name,
            boxes=boxes,
            condition=condition,
            is_hard_negative=bool(is_hard_neg),
            label_source="human",
            reviewed=True,
        )
    except (
        ConfigValidationError,
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.post("/api/annotate/review")
@roles_required("Admin")
def api_annotate_review() -> tuple[Response, int]:
    """Mark one or more labeled frames as human-reviewed (`[REQ-014-03]`)."""
    container = get_container()
    payload = read_json_object()
    images = payload.get("images")
    if not isinstance(images, list) or not images:
        return jsonify({"error": "'images' must be a non-empty list of filenames."}), 400
    reviewed = parse_bool(payload, "reviewed", default=True)
    bulk_accept = parse_bool(payload, "bulk_accept", default=False)
    assert reviewed is not None
    assert bulk_accept is not None
    try:
        res = container.annotator.mark_frames_reviewed(
            [str(x) for x in images],
            reviewed=bool(reviewed),
            provenance="bulk_accepted" if bulk_accept else "human",
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.get("/api/annotate/count-events")
@roles_required("Admin")
def api_annotate_count_events() -> Response:
    """Return an audit summary of locally imported manual crossing-event CSVs."""
    container = get_container()
    try:
        summaries = list_count_event_summaries(container.annotator.dataset_dir / "counts")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 409
    return jsonify({"events": summaries}), 200


@data_studio_bp.post("/api/annotate/count-events/import")
@roles_required("Admin")
def api_annotate_count_events_import() -> tuple[Response, int]:
    """Validate and atomically import one local-only clip-level event CSV."""
    container = get_container()
    upload = request.files.get("file")
    clip_id = str(request.form.get("clip_id") or "").strip()
    if upload is None or not upload.filename or not upload.filename.lower().endswith(".csv"):
        return jsonify({"error": "Provide a .csv count-event file."}), 400
    frames_meta = container.annotator.load_metadata().get("frames", {})
    clip_frames = [
        frame
        for frame in frames_meta.values()
        if str(frame.get("clip_id") or "") == clip_id
    ]
    durations = [
        float(frame["clip_duration_s"])
        for frame in clip_frames
        if frame.get("clip_duration_s") is not None
    ]
    if not clip_frames or not durations:
        return jsonify({"error": "clip_id must identify a sampled clip with duration metadata."}), 400
    config_path = container.ctx.repo_root / "configs" / "counting_lines.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        line_ids = {
            int(line["line_id"])
            for camera in (config.get("cameras") or {}).values()
            for line in camera.get("lines", [])
        }
        result = validate_and_import_count_events(
            upload.read(1_048_577),
            counts_dir=container.annotator.dataset_dir / "counts",
            clip_id=clip_id,
            clip_duration_s=max(durations),
            line_ids=sorted(line_ids),
            class_names=list(EXPECTED_CAMPUS_CLASSES.values()),
        )
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(result), 200


@data_studio_bp.post("/api/annotate/finalize")
@roles_required("Admin")
def api_annotate_finalize() -> tuple[Response, int]:
    """Rebuild leakage-free `train/val/test` splits, exclude unlabeled drafts, and sync DB `dataset_splits` (`[REQ-015-06]`)."""
    container = get_container()
    raw_payload = request.get_json(silent=True)
    payload = raw_payload if isinstance(raw_payload, dict) else {}
    exclude_unlabeled = parse_bool(payload, "exclude_unlabeled", default=True)
    seed = parse_int(payload, "seed", default=42)
    assert exclude_unlabeled is not None and seed is not None
    try:
        res = container.annotator.finalize_splits_and_profile(
            exclude_unlabeled=bool(exclude_unlabeled), seed=int(seed)
        )
        container.datasets.sync_splits_to_draft_datasets()
    except (ConfigValidationError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.post("/api/annotate/capture-source")
@roles_required("Admin")
def api_annotate_capture_source() -> tuple[Response, int]:
    """Sample frames from `webcam:N`, `rtsp://`, `http(s)://` stream, or video."""
    container = get_container()
    payload = read_json_object()
    sample_fps = parse_float(
        payload,
        "sample_fps",
        default=container.lifecycle_config.fps_profile.sample_fps,
    )
    max_frames = parse_int(payload, "max_frames", default=15, minimum=1)
    assert sample_fps is not None and max_frames is not None
    try:
        res = container.annotator.capture_source_frames(
            str(payload.get("source_uri") or ""),
            sample_fps=float(sample_fps),
            max_frames=int(max_frames),
            camera_prefix=str(payload.get("camera_prefix") or "gateA"),
            condition=str(payload.get("condition") or "day"),
            allow_loopback_http=container.ctx.allow_loopback_http,
        )
    except (ConfigValidationError, FileNotFoundError, RuntimeError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    container.vault.invalidate_cache()
    return jsonify(res), 200


@data_studio_bp.get("/api/vault/assets")
@roles_required("Admin")
def api_vault_list_assets() -> tuple[Response, int]:
    """List paginated project Data Vault items across 6 categories (`[REQ-CVA-22]`)."""
    container = get_container()
    category = (request.args.get("category") or "raw_videos").strip()
    page = query_int("page", 1, minimum=1)
    per_page = query_int("per_page", 24, minimum=1, maximum=100)
    q = (request.args.get("q") or "").strip()
    tier = (request.args.get("tier") or "all").strip()
    data = container.datasets.list_vault_assets(
        category, page=page, per_page=per_page, q=q, tier=tier
    )
    return jsonify(data), 200


@data_studio_bp.get("/api/vault/thumb")
@roles_required("Admin")
def api_vault_thumb() -> tuple[Response, int] | Response:
    """Serve disk-cached 320px JPEG video poster or resized image thumbnail (`[REQ-007-02]`)."""
    container = get_container()
    rel_path = (request.args.get("path") or "").strip()
    max_w = query_int("w", 320, minimum=64, maximum=1280)
    try:
        thumb_path = container.vault.get_or_create_thumbnail(rel_path, max_width=max_w)
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    except RuntimeError as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 500
    resp = send_file(thumb_path, mimetype="image/jpeg", conditional=True)
    resp.headers["Cache-Control"] = "private, max-age=86400"
    return resp


@data_studio_bp.get("/api/vault/media")
@roles_required("Admin")
def api_vault_stream_media() -> Response:
    """Stream allowlisted `data/` video or image with HTTP 206 Range support."""
    container = get_container()
    rel_path = (request.args.get("path") or "").strip()
    try:
        media_path = container.vault.resolve_media_file(rel_path)
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    resp = send_file(media_path, conditional=True)
    if media_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        resp.headers["Cache-Control"] = "private, max-age=300"
    return resp


@data_studio_bp.post("/api/media/upload")
@roles_required("Admin")
def api_media_upload() -> tuple[Response, int]:
    """Upload & OpenCV-verify a local video into `data/raw/uploads/<YYYY-MM-DD>/`."""
    container = get_container()
    file_obj = request.files.get("video") or request.files.get("file")
    if file_obj is None or not file_obj.filename:
        return jsonify({"error": "No video file provided in multipart upload."}), 400
    saved = container.vault.save_uploaded_video(
        file_obj.stream,
        file_obj.filename,
        max_bytes=container.ctx.max_upload_bytes,
    )
    return jsonify(saved), 201


@data_studio_bp.get("/api/data/sessions")
@roles_required("Admin")
def api_list_data_sessions() -> Response:
    """List Domain 2 `VideoSession` + `VideoClip` inventory."""
    container = get_container()
    return jsonify({"sessions": container.sessions.list_video_sessions_and_clips()})


@data_studio_bp.post("/api/data/sessions")
@roles_required("Admin")
def api_register_data_session() -> tuple[Response, int]:
    """Register a `VideoSession` and optional OpenCV-probed `VideoClip`."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.sessions.register_video_session_and_clip(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 201


@data_studio_bp.post("/api/data/sessions/scan")
@roles_required("Admin")
def api_scan_raw_clips_into_sessions() -> tuple[Response, int]:
    """Idempotently scan & register unindexed `data/raw/` clips grouped by folder."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.sessions.scan_and_register_raw_clips(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200


@data_studio_bp.get("/api/datasets")
@roles_required("Admin")
def api_list_datasets() -> Response:
    """List all Domain 2 `Dataset` versions."""
    container = get_container()
    return jsonify({"datasets": container.datasets.list_datasets()})


@data_studio_bp.post("/api/datasets")
@roles_required("Admin")
def api_create_dataset() -> tuple[Response, int]:
    """Create a mutable `draft` `Dataset` version."""
    container = get_container()
    payload = read_json_object()
    created_by = int(g.current_user.user_id) if getattr(g, "current_user", None) else None
    try:
        res = container.datasets.create_dataset_version(payload, created_by=created_by)
    except (ConfigValidationError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 201


@data_studio_bp.post("/api/datasets/<int:dataset_id>/split")
@roles_required("Admin")
def api_split_dataset(dataset_id: int) -> tuple[Response, int]:
    """Assign leakage-free session splits (`train`/`val`/`test`) to a draft Dataset."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.datasets.assign_dataset_splits(dataset_id, payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200


@data_studio_bp.post("/api/datasets/<int:dataset_id>/freeze")
@roles_required("Admin")
def api_freeze_dataset(dataset_id: int) -> tuple[Response, int]:
    """Validate anti-leakage + `dHash <= 4` and freeze Dataset into immutable snapshot."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.datasets.freeze_dataset_record(dataset_id, payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200


@data_studio_bp.get("/api/annotation-tasks")
@roles_required("Admin")
def api_list_annotation_tasks() -> Response:
    """List Domain 2 CVAT `AnnotationTask` records and QA telemetry."""
    container = get_container()
    return jsonify(
        {
            "tasks": container.cvat.list_annotation_tasks(),
            "cvat_base_url": container.lifecycle_config.annotation_cvat.cvat_url,
            "cvat_enabled": bool(container.lifecycle_config.annotation_cvat.cvat_url),
        }
    )


@data_studio_bp.post("/api/annotation-tasks")
@roles_required("Admin")
def api_create_annotation_task() -> tuple[Response, int]:
    """Create a Domain 2 `AnnotationTask`."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.cvat.create_annotation_task_record(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 201


@data_studio_bp.post("/api/annotation-tasks/<int:task_id>/prelabel")
@roles_required("Admin")
def api_prelabel_annotation_task(task_id: int) -> tuple[Response, int]:
    """Run offline COCO/SAHI pre-labeling on `task_id` (`test` blocked)."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.cvat.prelabel_annotation_task(task_id, payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200


@data_studio_bp.get("/api/annotation-tasks/<int:task_id>/export-cvat")
@roles_required("Admin")
def api_export_annotation_task_cvat(task_id: int) -> tuple[Response, int] | Response:
    """Download Ultralytics YOLO 1.0 ZIP bundle for local CVAT upload."""
    container = get_container()
    images_param = (request.args.get("images") or "").strip()
    images = (
        [s.strip() for s in images_param.split(",") if s.strip()]
        if images_param
        else None
    )
    try:
        zip_path = container.cvat.export_annotation_task_cvat_zip(
            task_id, images=images
        )
    except (ConfigValidationError, FileNotFoundError, ValueError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return send_file(zip_path, as_attachment=True, download_name=zip_path.name)


@data_studio_bp.post("/api/annotation-tasks/<int:task_id>/import-cvat")
@roles_required("Admin")
def api_import_annotation_task_cvat(task_id: int) -> tuple[Response, int]:
    """Stream & import reviewed CVAT YOLO ZIP through 4 validation gates + Hungarian QA (`[REQ-010-09]`)."""
    container = get_container()
    up_file = request.files.get("file") or request.files.get("zip")
    payload = request.get_json(silent=True) if up_file is None else None
    payload_dict = payload if isinstance(payload, dict) else {}
    zip_rel = str(payload_dict.get("zip_path") or "").strip() or None
    try:
        res = container.cvat.import_annotation_task_cvat_zip(
            task_id,
            zip_stream=(up_file.stream if up_file is not None else None),
            zip_rel_path=zip_rel,
        )
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 200


@data_studio_bp.get("/api/dataset/explorer/tree")
@roles_required("Admin")
def api_dataset_explorer_tree() -> Response:
    """Return Dataset Studio file-explorer folder hierarchy across all 6 project data/model roots (`[REQ-015-08]`)."""
    container = get_container()
    raw_fo = request.args.get("folders_only")
    folders_only = (
        True
        if raw_fo is None or not raw_fo.strip()
        else raw_fo.strip().lower() not in {"0", "false", "no", "off"}
    )
    return jsonify(
        container.datasets.build_dataset_explorer_tree(folders_only=folders_only)
    )


@data_studio_bp.get("/api/dataset/explorer/inspect")
@roles_required("Admin")
def api_dataset_explorer_inspect() -> tuple[Response, int]:
    """Inspect a strictly confined folder, virtual split, image+boxes, video, weight, or manifest (`[REQ-015-08]`)."""
    container = get_container()
    node_path = (
        request.args.get("path") or request.args.get("rel_path") or ""
    ).strip()
    virtual_split = (request.args.get("virtual_split") or "").strip()
    page = query_int("page", 1, minimum=1)
    per_page = query_int("per_page", 60, minimum=1, maximum=200)
    q = (request.args.get("q") or "").strip()
    sort = (request.args.get("sort") or "name_asc").strip()
    try:
        info = container.datasets.inspect_dataset_explorer_node(
            node_path,
            virtual_split=virtual_split,
            page=page,
            per_page=per_page,
            q=q,
            sort=sort,
        )
    except ConfigValidationError as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    return jsonify(info), 200


@data_studio_bp.get("/api/dataset/explorer/thumb")
@roles_required("Admin")
def api_dataset_explorer_thumb() -> tuple[Response, int] | Response:
    """Serve disk-cached JPEG video/image thumbnail (or sandboxed SVG) across all Explorer roots."""
    container = get_container()
    rel_path = (request.args.get("path") or request.args.get("rel_path") or "").strip()
    max_w = query_int("w", 320, minimum=64, maximum=640)
    try:
        thumb_path = container.datasets.resolve_explorer_thumb_file(
            rel_path, max_width=max_w
        )
    except ConfigValidationError as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    except ExplorerMediaDecodeError as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 422

    if thumb_path.suffix.lower() == ".svg":
        resp = send_file(thumb_path, mimetype="image/svg+xml", conditional=True)
        resp.headers["Content-Security-Policy"] = "sandbox"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "private, max-age=86400"
        return resp

    resp = send_file(thumb_path, mimetype="image/jpeg", conditional=True)
    resp.headers["Cache-Control"] = "private, max-age=86400"
    return resp


@data_studio_bp.get("/api/dataset/explorer/media")
@roles_required("Admin")
def api_dataset_explorer_media() -> tuple[Response, int] | Response:
    """Stream a strictly confined image or video preview inside Dataset Explorer (`[REQ-015-08]`)."""
    container = get_container()
    rel_path = (request.args.get("path") or request.args.get("rel_path") or "").strip()
    try:
        media_path = container.datasets.resolve_explorer_media_file(rel_path)
    except ConfigValidationError as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    ext = media_path.suffix.lower()
    if ext == ".svg":
        resp = send_file(media_path, mimetype="image/svg+xml", conditional=True)
        resp.headers["Content-Security-Policy"] = "sandbox"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "private, max-age=300"
        return resp
    resp = send_file(media_path, conditional=True)
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        resp.headers["Cache-Control"] = "private, max-age=300"
    return resp
