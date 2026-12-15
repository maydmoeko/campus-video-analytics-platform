"""4-slot YOLOv8 routing, model registry, and settings context service."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from video_analytics.common.config import (
    VALID_YOLO_SCALES,
    ConfigValidationError,
    FPSProfileConfig,
    LifecycleConfig,
    ModelRoutingConfig,
    PhotometricConfig,
    load_model_config,
    load_tracker_config,
    save_lifecycle_config,
)
from video_analytics.common.paths import lifecycle_override_path
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.storage.models import ModelVersion
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper


class ModelRoutingService:
    """Typed service managing 4-slot YOLOv8 routing, promotion gates, and registry listing."""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def _build_routing_payload(self, detectors: list[ModelVersion]) -> dict[str, Any]:
        lc = self.ctx.lifecycle_config
        det_list = [
            {
                "model_id": int(m.model_id),
                "name": m.name,
                "version": m.version,
                "weights_path": m.weights_path,
                "gate_certified": bool((m.config or {}).get("gate_certified", False)),
                "last_gate_eval": (m.config or {}).get("last_gate_eval"),
            }
            for m in detectors
        ]
        active_id = (
            lc.model_routing.active_live_detector_model_id
            or self.ctx.orchestrator.detector_model_id
        )
        return {
            "scales": sorted(VALID_YOLO_SCALES),
            "routing": {
                "pre_annotation_model": lc.model_routing.pre_annotation_model,
                "training_base_scale": lc.model_routing.training_base_scale,
                "evaluation_candidate_model_id": lc.model_routing.evaluation_candidate_model_id,
                "active_live_detector_model_id": active_id,
            },
            "fps_profile": {
                "native_fps": lc.fps_profile.native_fps,
                "sample_fps": lc.fps_profile.sample_fps,
                "lost_hold_seconds": lc.fps_profile.lost_hold_seconds,
                "drop_frames_when_behind": lc.fps_profile.drop_frames_when_behind,
                "min_track_frames": lc.fps_profile.min_track_frames,
                "computed_track_buffer": max(
                    5,
                    int(
                        round(
                            lc.fps_profile.lost_hold_seconds
                            * lc.fps_profile.native_fps
                        )
                    ),
                ),
            },
            "photometric": {
                "enable_low_light_clahe": lc.photometric.enable_low_light_clahe,
                "clahe_luma_threshold": lc.photometric.clahe_luma_threshold,
                "clahe_clip_limit": lc.photometric.clahe_clip_limit,
                "min_box_area_px": lc.photometric.min_box_area_px,
                "max_aspect_ratio": lc.photometric.max_aspect_ratio,
            },
            "promotion_gates": {
                "require_passing_gate": lc.promotion_gates.require_passing_gate,
                "min_map50": lc.promotion_gates.min_map50,
                "min_mota": lc.promotion_gates.min_mota,
                "min_idf1": lc.promotion_gates.min_idf1,
                "max_id_switch_rate": lc.promotion_gates.max_id_switch_rate,
                "min_counting_accuracy_pct": lc.promotion_gates.min_counting_accuracy_pct,
                "min_live_fps": lc.promotion_gates.min_live_fps,
            },
            "detector_models": det_list,
        }

    def get_model_routing_context(self) -> dict[str, Any]:
        """Return 4-slot YOLOv8 routing, CCTV FPS profile, photometric filter, and detector models."""
        with self.ctx.db_scope() as session:
            detectors = AnalyticsRepository(session).list_model_versions(kind="detector")
        return self._build_routing_payload(detectors)

    def load_settings_context(self) -> dict[str, Any]:
        """Fetch active camera, counting lines, detector config, and routing in a single DB scope."""
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(self.ctx.orchestrator.camera_id)
            lines = repo.list_active_counting_lines(self.ctx.orchestrator.camera_id)
            det = repo.get_model_version(self.ctx.orchestrator.detector_model_id)
            runs = repo.list_recent_pipeline_runs(limit=10)
            detectors = repo.list_model_versions(kind="detector")

        det_cfg = dict((det.config if det is not None else None) or {})
        return {
            "camera": {
                "camera_id": cam.camera_id if cam else self.ctx.orchestrator.camera_id,
                "name": cam.name if cam else self.ctx.orchestrator.camera_name,
                "location": cam.location if cam else "",
                "source_type": cam.source_type if cam else "file",
            },
            "detector": {
                "name": det.name if det else "yolov8s",
                "version": det.version if det else "8.1-fp32",
                "conf_threshold": float(det_cfg.get("conf_threshold", 0.25)),
                "iou_threshold": float(det_cfg.get("iou_threshold", 0.45)),
                "imgsz": int(det_cfg.get("imgsz", 640)),
                "half": False,
            },
            "lines": [
                {
                    "line_id": ln.line_id,
                    "name": ln.name,
                    "frame_width": ln.frame_width,
                    "frame_height": ln.frame_height,
                    "coordinates": ln.coordinates,
                    "in_direction": ln.in_direction,
                }
                for ln in lines
            ],
            "recent_runs": [
                {
                    "run_id": r.run_id,
                    "source_uri": r.source_uri,
                    "status": r.status,
                    "started_at": r.started_at.isoformat(),
                }
                for r in runs
            ],
            "routing_ctx": self._build_routing_payload(detectors),
        }

    def update_model_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate & persist 4-slot YOLOv8 routing + FPS/photometric settings (`[REQ-CVA-20]`)."""
        curr = self.ctx.lifecycle_config
        pre_ann = (
            str(payload.get("pre_annotation_model", curr.model_routing.pre_annotation_model))
            .strip()
            .lower()
        )
        if pre_ann.endswith(".pt"):
            pre_ann = pre_ann[:-3]
        train_scale = (
            str(payload.get("training_base_scale", curr.model_routing.training_base_scale))
            .strip()
            .lower()
        )
        if train_scale.endswith(".pt"):
            train_scale = train_scale[:-3]

        if pre_ann not in VALID_YOLO_SCALES or train_scale not in VALID_YOLO_SCALES:
            raise ConfigValidationError(
                f"YOLOv8 scale must be one of {sorted(VALID_YOLO_SCALES)}."
            )

        raw_eval_id = payload.get(
            "evaluation_candidate_model_id",
            curr.model_routing.evaluation_candidate_model_id,
        )
        eval_id = int(raw_eval_id) if raw_eval_id not in (None, "") else None

        raw_active_id = payload.get(
            "active_live_detector_model_id",
            curr.model_routing.active_live_detector_model_id,
        )
        active_id = int(raw_active_id) if raw_active_id not in (None, "") else None
        force_promote = bool(payload.get("force_promote", False))

        promoted_det_row: dict[str, Any] | None = None
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            if eval_id is not None:
                ev_m = repo.get_detector_model(eval_id)
                if ev_m is None:
                    raise ConfigValidationError(
                        f"evaluation_candidate_model_id={eval_id} not found."
                    )
            if active_id is not None:
                act_m = repo.get_detector_model(active_id)
                if act_m is None:
                    raise ConfigValidationError(
                        f"active_live_detector_model_id={active_id} not found."
                    )
                is_certified = bool((act_m.config or {}).get("gate_certified", False))
                if (
                    curr.promotion_gates.require_passing_gate
                    and not is_certified
                    and not force_promote
                    and active_id != self.ctx.orchestrator.detector_model_id
                ):
                    raise ConfigValidationError(
                        "Gate T1-T4 certification is required before promoting model_id="
                        f"{active_id} to live CCTV (run 4-Gate Testing first or set force_promote=True)."
                    )
                promoted_det_row = {
                    "model_id": int(act_m.model_id),
                    "scale": act_m.name if act_m.name in VALID_YOLO_SCALES else "yolov8s",
                    "weights_path": act_m.weights_path or f"models/weights/{act_m.name}.pt",
                }

        new_fps = FPSProfileConfig(
            native_fps=float(payload.get("native_fps", curr.fps_profile.native_fps)),
            sample_fps=float(payload.get("sample_fps", curr.fps_profile.sample_fps)),
            lost_hold_seconds=float(
                payload.get("lost_hold_seconds", curr.fps_profile.lost_hold_seconds)
            ),
            drop_frames_when_behind=bool(
                payload.get(
                    "drop_frames_when_behind", curr.fps_profile.drop_frames_when_behind
                )
            ),
            min_track_frames=max(
                1,
                int(payload.get("min_track_frames", curr.fps_profile.min_track_frames)),
            ),
        )
        new_photo = PhotometricConfig(
            enable_low_light_clahe=bool(
                payload.get(
                    "enable_low_light_clahe", curr.photometric.enable_low_light_clahe
                )
            ),
            clahe_luma_threshold=float(
                payload.get(
                    "clahe_luma_threshold", curr.photometric.clahe_luma_threshold
                )
            ),
            clahe_clip_limit=float(
                payload.get("clahe_clip_limit", curr.photometric.clahe_clip_limit)
            ),
            min_box_area_px=float(
                payload.get("min_box_area_px", curr.photometric.min_box_area_px)
            ),
            max_aspect_ratio=float(
                payload.get("max_aspect_ratio", curr.photometric.max_aspect_ratio)
            ),
            roi_polygon_normalized=curr.photometric.roi_polygon_normalized,
        )
        new_lc = LifecycleConfig(
            model_routing=ModelRoutingConfig(
                pre_annotation_model=pre_ann,
                training_base_scale=train_scale,
                evaluation_candidate_model_id=eval_id,
                active_live_detector_model_id=active_id,
            ),
            fps_profile=new_fps,
            photometric=new_photo,
            promotion_gates=curr.promotion_gates,
            annotation_cvat=curr.annotation_cvat,
        )
        save_lifecycle_config(new_lc, lifecycle_override_path(self.ctx.repo_root))
        self.ctx.lifecycle_config = new_lc

        self.ctx.orchestrator.photometric = PhotometricPreconditioner.from_config(new_photo)
        self.ctx.orchestrator.min_box_area_px = new_photo.min_box_area_px
        self.ctx.orchestrator.max_aspect_ratio = new_photo.max_aspect_ratio
        trk_yaml = self.ctx.repo_root / "configs" / "tracking.yaml"
        base_trk = load_tracker_config(trk_yaml) if trk_yaml.is_file() else None
        self.ctx.orchestrator.tracker = ByteTrackerWrapper.from_camera_fps(
            base_trk,
            native_fps=new_fps.native_fps,
            lost_hold_seconds=new_fps.lost_hold_seconds,
        )

        if promoted_det_row is not None:
            if self.ctx.detector_override is not None:
                next_det: DetectorProtocol = self.ctx.detector_override
            else:
                base_mcfg = load_model_config(self.ctx.repo_root / "configs" / "model.yaml")
                next_det = YOLODetector(
                    replace(
                        base_mcfg,
                        scale=promoted_det_row["scale"],
                        weights_path=promoted_det_row["weights_path"],
                        half=False,
                    ),
                    repo_root=self.ctx.repo_root,
                )
            self.ctx.orchestrator.swap_detector(
                detector=next_det,
                detector_model_id=promoted_det_row["model_id"],
            )

        ctx_out = self.get_model_routing_context()
        return {"status": "updated", **ctx_out}

    def _inspect_weights_file(self, weights_path: str | None) -> tuple[bool, float | None]:
        raw = str(weights_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw:
            return False, None
        root = self.ctx.repo_root.resolve()
        candidate = (root / raw).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return False, None
        if not candidate.is_file():
            return False, None
        try:
            size_mb = round(candidate.stat().st_size / (1024 * 1024), 2)
        except OSError:
            return False, None
        return True, size_mb

    def list_model_versions(self) -> list[dict[str, Any]]:
        """List registered `ModelVersion` checkpoints in a single DB query."""
        lc = self.ctx.lifecycle_config
        active_id = (
            lc.model_routing.active_live_detector_model_id
            or self.ctx.orchestrator.detector_model_id
        )
        eval_id = lc.model_routing.evaluation_candidate_model_id

        with self.ctx.db_scope() as session:
            rows = AnalyticsRepository(session).list_model_versions()

        out: list[dict[str, Any]] = []
        for m in rows:
            cfg = m.config or {}
            exists, size_mb = self._inspect_weights_file(m.weights_path)
            out.append(
                {
                    "model_id": int(m.model_id),
                    "name": m.name,
                    "version": m.version,
                    "kind": m.kind,
                    "framework": m.framework,
                    "status": m.status,
                    "weights_path": m.weights_path,
                    "weights_exists": exists,
                    "weights_size_mb": size_mb,
                    "weights_sha256": m.weights_sha256,
                    "dataset_id": m.dataset_id,
                    "training_job_id": m.training_job_id,
                    "parent_model_id": m.parent_model_id,
                    "gate_certified": bool(cfg.get("gate_certified")),
                    "last_gate_eval": cfg.get("last_gate_eval"),
                    "is_active_live": active_id == int(m.model_id),
                    "is_eval_candidate": eval_id == int(m.model_id),
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
            )
        return out


# Backward-compatible export alias
ModelRoutingServiceMixin = ModelRoutingService
