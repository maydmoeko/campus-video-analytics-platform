"""Group 3 Models Blueprint: Training Studio, 4-Gate Evaluation, and Model Registry."""

from __future__ import annotations

from flask import Blueprint, Response, g, jsonify, render_template, request

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.auth import roles_required
from video_analytics.dashboard.errors import (
    ResourceConflictError,
    ResourceNotFoundError,
    sanitize_error_message,
)
from video_analytics.dashboard.extensions import get_container
from video_analytics.dashboard.schemas import (
    parse_bool,
    parse_int,
    query_int,
    read_json_object,
)

models_ml_bp = Blueprint("models_ml", __name__)


@models_ml_bp.get("/training")
@models_ml_bp.get("/models/training")
@roles_required("Admin")
def training_view() -> str:
    """Admin-only focused Training Studio view (`/training`, `/models/training`)."""
    container = get_container()
    datasets = container.datasets.list_datasets()
    frozen_datasets = [d for d in datasets if d.get("status") == "frozen"]
    return render_template(
        "models/training.html",
        active_nav="training",
        datasets=datasets,
        frozen_datasets=frozen_datasets,
        jobs=container.training.list_training_jobs(),
        training_state=container.training.get_training_state(),
        training_base_scale=container.lifecycle_config.model_routing.training_base_scale,
    )


@models_ml_bp.get("/models/evaluation")
@roles_required("Admin")
def models_evaluation_view() -> str:
    """Admin-only Quantitative Evaluation & 4-Gate Certification view."""
    container = get_container()
    return render_template(
        "models/models_evaluation.html",
        active_nav="evaluation",
        eval_ctx=container.evaluation.load_evaluation_context(),
        experiments=container.evaluation.list_experiments_summary(),
    )


@models_ml_bp.get("/models/registry")
@roles_required("Admin")
def models_registry_view() -> str:
    """Admin-only Model Registry & 4-Slot YOLOv8 Live Promotion view."""
    container = get_container()
    return render_template(
        "models/models_registry.html",
        active_nav="registry",
        models=container.routing.list_model_versions(),
        routing_ctx=container.routing.get_model_routing_context(),
    )


@models_ml_bp.post("/api/train")
@models_ml_bp.post("/api/training/jobs")
@roles_required("Admin")
def api_trigger_train() -> tuple[Response, int]:
    """Trigger hardware-safe YOLOv8 model training (`409` if GPU busy)."""
    container = get_container()
    payload = read_json_object()

    scale = str(payload.get("scale", "yolov8s")).strip()
    epochs = parse_int(payload, "epochs", default=50)
    imgsz = parse_int(payload, "imgsz", default=640)
    batch = parse_int(payload, "batch", default=8)
    seed = parse_int(payload, "seed", default=42)
    rect = parse_bool(payload, "rect", default=True)
    profile = str(payload.get("profile", "campus_lighting")).strip()
    precision = str(payload.get("precision", "auto")).strip().lower()
    dataset_id = parse_int(payload, "dataset_id", allow_none=True)
    base_model_id = parse_int(payload, "base_model_id", allow_none=True)
    created_by = (
        int(g.current_user.user_id) if getattr(g, "current_user", None) else None
    )
    dry_run = parse_bool(payload, "dry_run", default=False)
    synchronous = parse_bool(payload, "synchronous", default=False)

    assert epochs is not None and imgsz is not None and batch is not None and seed is not None
    try:
        acquired, info = container.training.trigger_training(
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
        return jsonify({"error": sanitize_error_message(str(exc))}), 400

    if not acquired:
        code = 409 if info.get("status") == "busy" else 400
        return jsonify(info), code
    return jsonify(info), (200 if synchronous else 202)


@models_ml_bp.get("/api/training/jobs")
@roles_required("Admin")
def api_list_training_jobs() -> Response:
    """List isolated Domain 3 `TrainingJob` records and live training state."""
    container = get_container()
    return jsonify(
        {
            "jobs": container.training.list_training_jobs(),
            "training_state": container.training.get_training_state(),
        }
    )


@models_ml_bp.get("/api/training/jobs/<int:job_id>/curves")
@roles_required("Admin")
def api_training_job_curves(job_id: int) -> tuple[Response, int]:
    """Return Ultralytics `results.csv` loss & mAP curves for `job_id`."""
    container = get_container()
    try:
        curves = container.training.get_training_curves(job_id)
    except ConfigValidationError:
        raise
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    return jsonify(curves), 200


@models_ml_bp.get("/api/training/jobs/<int:job_id>/log")
@roles_required("Admin")
def api_training_job_log(job_id: int) -> tuple[Response, int]:
    """Return bounded trailing `train.log` lines (`<= 400`) for `job_id`."""
    container = get_container()
    tail = query_int("tail", 200, minimum=1, maximum=400)
    try:
        payload = container.training.get_training_log(job_id, tail=tail)
    except ConfigValidationError:
        raise
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    return jsonify(payload), 200


@models_ml_bp.post("/api/training/jobs/<int:job_id>/cancel")
@roles_required("Admin")
def api_cancel_training_job(job_id: int) -> tuple[Response, int]:
    """Terminate an active running training job cleanly and release GPU lock."""
    container = get_container()
    try:
        res = container.training.cancel_training_job(job_id)
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    except RuntimeError as exc:
        raise ResourceConflictError(str(exc)) from exc
    return jsonify(res), 200


@models_ml_bp.get("/api/models/versions")
@roles_required("Admin")
def api_list_model_versions() -> Response:
    """List registered `ModelVersion` checkpoints with SHA-256 & dataset provenance."""
    container = get_container()
    return jsonify({"models": container.routing.list_model_versions()})


@models_ml_bp.get("/api/models/routing")
@roles_required("Admin")
def api_get_model_routing() -> Response:
    """Return 4-slot YOLOv8 routing & CCTV FPS/photometric lifecycle settings."""
    container = get_container()
    return jsonify(container.routing.get_model_routing_context())


@models_ml_bp.post("/api/models/routing")
@roles_required("Admin")
def api_post_model_routing() -> tuple[Response, int]:
    """Update 4-slot YOLOv8 routing & promote certified detector to live CCTV."""
    container = get_container()
    payload = read_json_object()
    try:
        updated = container.routing.update_model_routing(payload)
    except (ConfigValidationError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(updated), 200


@models_ml_bp.post("/api/evaluate/run")
@models_ml_bp.post("/api/evaluations/run")
@roles_required("Admin")
def api_run_testing_gates() -> tuple[Response, int]:
    """Execute the 4-Gate Testing Suite (`T1..T4`) for a candidate detector."""
    container = get_container()
    payload = read_json_object()
    if not container.ctx.training_lock.acquire(blocking=False):
        return (
            jsonify(
                {
                    "status": "busy",
                    "error": "GPU is currently busy with another job.",
                }
            ),
            409,
        )
    try:
        report = container.evaluation.run_testing_gates(payload)
    except (ConfigValidationError, FileNotFoundError, ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    finally:
        container.ctx.training_lock.release()
    return jsonify(report), 200
