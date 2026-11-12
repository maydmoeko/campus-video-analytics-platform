"""Background pipeline worker, standby/live MJPEG generator, CSV exporter, and GTX 1080 GPU lock."""

from __future__ import annotations

import csv
import io
import json
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import (
    FramePacket,
    LatestFrameVideoSource,
    OpenCVVideoSource,
    VALID_VIDEO_FILE_EXTS,
    parse_capture_target,
)
from video_analytics.common.config import (
    ConfigValidationError,
    CountingLineSpec,
    EXPECTED_CAMPUS_CLASSES,
    FPSProfileConfig,
    LifecycleConfig,
    ModelRoutingConfig,
    PhotometricConfig,
    VALID_YOLO_SCALES,
    load_lifecycle_config,
    load_model_config,
    load_tracker_config,
    save_lifecycle_config,
)
from video_analytics.common.logging import get_logger
from video_analytics.counting.virtual_line import VirtualLineCounter
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.curation import (
    MENUS_REFERENCE,
    THREE_CAUTIONS,
)
from video_analytics.dataset.vault import DataVaultService
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.evaluation.gate_runner import GateEvaluationRunner
from video_analytics.pipeline.orchestrator import (
    PipelineOrchestrator,
    counting_line_row_to_spec,
)
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper
from video_analytics.storage.models import (
    Camera,
    CountingLine,
    EvaluationRun,
    ModelVersion,
    PipelineRun,
    utcnow,
)
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope

logger = get_logger("dashboard.services")


class DashboardRuntime:
    """Thread-safe service layer shared between Flask HTTP handlers and background workers."""

    def __init__(
        self,
        *,
        engine: Engine,
        session_factory: sessionmaker[Session],
        database_url: str,
        repo_root: Path,
        detector_override: DetectorProtocol | None = None,
        pre_annotator_override: DetectorProtocol | None = None,
        capture_source_factory: Callable[[str], Iterable[FramePacket]] | None = None,
        allow_loopback_http: bool = False,
        max_upload_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.engine = engine
        self.session_factory = session_factory
        self.database_url = database_url
        self.repo_root = repo_root
        self._detector_override = detector_override
        self._capture_source_factory = capture_source_factory
        self.allow_loopback_http = bool(allow_loopback_http)
        self.max_upload_bytes = int(max_upload_bytes)

        scripts_dir = str(self.repo_root / "scripts")
        real_scripts = str(Path(__file__).resolve().parents[3] / "scripts")
        for sdir in (scripts_dir, real_scripts):
            if Path(sdir).is_dir() and sdir not in sys.path:
                sys.path.insert(0, sdir)

        self.lifecycle_config: LifecycleConfig = load_lifecycle_config(
            self.repo_root / "configs" / "lifecycle.yaml"
        )
        self.annotator = AnnotationStudioService(
            repo_root=self.repo_root,
            pre_annotator_override=pre_annotator_override,
            capture_source_factory=capture_source_factory,
        )
        self.vault = DataVaultService(repo_root=self.repo_root)

        cam_id, det_id, trk_id = self._resolve_default_pipeline_entities()
        if self.lifecycle_config.model_routing.active_live_detector_model_id is not None:
            det_id = self.lifecycle_config.model_routing.active_live_detector_model_id

        trk_yaml = self.repo_root / "configs" / "tracking.yaml"
        base_trk_cfg = load_tracker_config(trk_yaml) if trk_yaml.is_file() else None
        fps_tracker = ByteTrackerWrapper.from_camera_fps(
            base_trk_cfg,
            native_fps=self.lifecycle_config.fps_profile.native_fps,
            lost_hold_seconds=self.lifecycle_config.fps_profile.lost_hold_seconds,
        )
        photometric = PhotometricPreconditioner.from_config(
            self.lifecycle_config.photometric
        )

        self.orchestrator = PipelineOrchestrator(
            session_factory=self.session_factory,
            camera_id=cam_id,
            detector_model_id=det_id,
            tracker_model_id=trk_id,
            detector=detector_override,
            tracker=fps_tracker,
            photometric=photometric,
            roi_polygon_norm=self.lifecycle_config.photometric.roi_polygon_normalized,
            min_box_area_px=self.lifecycle_config.photometric.min_box_area_px,
            max_aspect_ratio=self.lifecycle_config.photometric.max_aspect_ratio,
            min_track_frames=self.lifecycle_config.fps_profile.min_track_frames,
            encode_jpeg=True,
            repo_root=self.repo_root,
        )

        # Single-GPU mutex preventing concurrent training jobs on GTX 1080 (SPEC-001 Sec 6)
        self.training_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stream_thread: threading.Thread | None = None
        self._training_thread: threading.Thread | None = None
        self._training_state: dict[str, Any] = {
            "status": "idle",
            "scale": None,
            "epochs": None,
            "dry_run": None,
            "updated_at": utcnow().isoformat(),
            "error": None,
        }
        self._standby_cache: dict[tuple[str, str], bytes] = {}

    def _resolve_default_pipeline_entities(self) -> tuple[int, int, int | None]:
        from seed_db import seed_seminar2_defaults

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cams = repo.list_active_cameras(status=None)
            det = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "detector")
                .order_by(ModelVersion.model_id.desc())
            )
            if not cams or det is None:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=self.repo_root / "configs" / "model.yaml",
                    tracking_config_path=self.repo_root / "configs" / "tracking.yaml",
                    counting_lines_config_path=self.repo_root
                    / "configs"
                    / "counting_lines.yaml",
                )
                return (
                    seeded.camera_id,
                    seeded.detector_model_id,
                    seeded.tracker_model_id,
                )

            trk = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "tracker")
                .order_by(ModelVersion.model_id.desc())
            )
            return (
                int(cams[0].camera_id),
                int(det.model_id),
                int(trk.model_id) if trk is not None else None,
            )

    def build_standby_jpeg(self, camera_name: str, status: str) -> bytes:
        """Render and cache a clean 1280x720 standby frame when no live video has run yet."""
        key = (camera_name, status)
        cached = self._standby_cache.get(key)
        if cached is not None:
            return cached

        canvas = np.full((720, 1280, 3), (24, 28, 36), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (1280, 48), (15, 18, 25), -1)
        cv2.putText(
            canvas,
            f"CAM: {camera_name}  |  STATUS: {status.upper()}  |  YOLOv8 FP32 + ByteTrack",
            (20, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 238, 248),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Campus Video Analytics Stream Ready",
            (355, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (130, 200, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Start a recorded .mp4 clip or RTSP feed from the Operator panel",
            (315, 392),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (175, 185, 200),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("Failed to encode standby JPEG frame.")
        data = buf.tobytes()
        self._standby_cache[key] = data
        return data

    def iter_mjpeg_frames(
        self,
        *,
        single_frame: bool = False,
        fps_cap: float = 20.0,
    ) -> Iterator[bytes]:
        """Yield `multipart/x-mixed-replace` JPEG frames without blocking GPU inference."""
        interval = 1.0 / max(1.0, fps_cap)
        while True:
            snap = self.orchestrator.get_snapshot()
            jpeg = snap.latest_jpeg or self.build_standby_jpeg(
                snap.camera_name, snap.status
            )
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
            )
            yield header + jpeg + b"\r\n"
            if single_frame:
                break
            time.sleep(interval)

    def build_stats_payload(self, *, camera_id: int | None = None) -> dict[str, Any]:
        """Combine sub-millisecond live snapshot with 3NF DB aggregates for `/api/stats`."""
        snap = self.orchestrator.get_snapshot()
        target_cam = camera_id if camera_id is not None else snap.camera_id

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            db_counts = repo.get_counts_by_class(camera_id=target_cam)
            hourly = repo.get_hourly_counts(camera_id=target_cam)
            recent_db = repo.list_recent_events(limit=15, camera_id=target_cam)

        total_in = sum(v["IN"] for v in db_counts.values())
        total_out = sum(v["OUT"] for v in db_counts.values())
        active_inside = max(0, total_in - total_out)

        with self._state_lock:
            train_info = dict(self._training_state)

        return {
            "run_id": snap.run_id,
            "camera_id": target_cam,
            "camera_name": snap.camera_name,
            "status": snap.status,
            "source_uri": snap.source_uri,
            "frame_index": snap.frame_index,
            "fps": round(snap.fps, 2),
            "inference_ms": round(snap.inference_ms, 2),
            "active_tracks_count": snap.active_tracks_count,
            "total_in": total_in,
            "total_out": total_out,
            "active_inside": active_inside,
            "counts_by_class": db_counts,
            "hourly_counts": [
                {
                    "hour_utc": item["hour_utc"].isoformat(),
                    "IN": item["IN"],
                    "OUT": item["OUT"],
                }
                for item in hourly
            ],
            "recent_events": [
                {
                    "event_id": ev["event_id"],
                    "event_timestamp": ev["event_timestamp"].isoformat(),
                    "camera_name": ev["camera_name"],
                    "line_name": ev["line_name"],
                    "class_name": ev["class_name"],
                    "direction": ev["direction"],
                    "tracker_track_id": ev["tracker_track_id"],
                    "confidence_score": ev["confidence_score"],
                }
                for ev in recent_db
            ],
            "training": train_info,
            "updated_at": snap.updated_at.isoformat(),
        }

    def export_events_csv(
        self,
        *,
        camera_id: int | None = None,
        limit: int = 5000,
    ) -> str:
        """Render 3NF crossing events into RFC-4180 CSV text for `/api/reports/export.csv`."""
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            events = repo.list_recent_events(limit=limit, camera_id=camera_id)

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            [
                "event_id",
                "event_timestamp_utc",
                "camera_name",
                "line_name",
                "class_name",
                "direction",
                "tracker_track_id",
                "frame_index",
                "video_time_s",
                "confidence_score",
            ]
        )
        for ev in reversed(events):
            conf_str = (
                f"{ev['confidence_score']:.4f}"
                if ev["confidence_score"] is not None
                else ""
            )
            writer.writerow(
                [
                    ev["event_id"],
                    ev["event_timestamp"].isoformat(),
                    ev["camera_name"],
                    ev["line_name"],
                    ev["class_name"],
                    ev["direction"],
                    ev["tracker_track_id"],
                    ev["frame_index"],
                    f"{ev['video_time_s']:.3f}",
                    conf_str,
                ]
            )
        return buf.getvalue()

    def start_video_stream(
        self,
        *,
        video_source: str,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        """Launch background `OpenCVVideoSource -> PipelineOrchestrator` thread (`file`/`rtsp`/`http`/`webcam`)."""
        target = parse_capture_target(
            video_source,
            repo_root=self.repo_root,
            allow_loopback_http=self.allow_loopback_http,
        )

        self.stop_video_stream()
        from run_pipeline import parse_recorded_timestamp

        rec_utc = parse_recorded_timestamp(target.source_uri)

        def _worker() -> None:
            try:
                if self._capture_source_factory is not None and target.is_live:
                    ctx_src = self._capture_source_factory(target.source_uri)
                    use_latest = False
                else:
                    base_src = OpenCVVideoSource(
                        target.open_arg,
                        fallback_fps=self.lifecycle_config.fps_profile.native_fps,
                        max_frames=max_frames,
                        allow_loopback_http=self.allow_loopback_http,
                    )
                    use_latest = (
                        target.is_live
                        and self.lifecycle_config.fps_profile.drop_frames_when_behind
                    )
                    ctx_src = LatestFrameVideoSource(base_src) if use_latest else base_src
                with ctx_src as src:
                    self.orchestrator.run_source(
                        src,
                        source_uri=target.source_uri,
                        recorded_start_at=rec_utc,
                        params={
                            "half": False,
                            "source_kind": target.kind,
                            "native_fps": self.lifecycle_config.fps_profile.native_fps,
                            "drop_frames_when_behind": use_latest,
                        },
                    )
            except Exception as exc:
                logger.error("Background video stream failed: %s", exc)

        t = threading.Thread(target=_worker, name="cva-stream-worker", daemon=True)
        self._stream_thread = t
        t.start()
        return {
            "status": "started",
            "source_uri": target.source_uri,
            "source_kind": target.kind,
        }

    def stop_video_stream(self) -> dict[str, Any]:
        """Signal the active video worker thread (if any) to stop cleanly."""
        self.orchestrator.request_stop()
        t = self._stream_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        return {"status": "stopped"}

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist detector thresholds (`FP32` `half=False`) and optional line coords."""
        if "half" in payload and payload["half"] is not False:
            raise ConfigValidationError(
                "GTX 1080 Pascal GP104 requires FP32 inference (half must be False)."
            )

        conf = float(payload.get("conf_threshold", 0.25))
        iou = float(payload.get("iou_threshold", 0.45))
        if not (0.05 <= conf <= 0.99):
            raise ConfigValidationError("conf_threshold must be between 0.05 and 0.99.")
        if not (0.05 <= iou <= 0.99):
            raise ConfigValidationError("iou_threshold must be between 0.05 and 0.99.")

        line_coords = payload.get("line_coordinates")
        in_dir = payload.get("in_direction")

        with session_scope(self.session_factory) as session:
            det = session.get(ModelVersion, self.orchestrator.detector_model_id)
            if det is not None:
                cfg = dict(det.config or {})
                cfg["conf_threshold"] = conf
                cfg["iou_threshold"] = iou
                cfg["half"] = False
                det.config = cfg

            updated_specs: list[CountingLineSpec] | None = None
            if line_coords is not None or in_dir is not None:
                repo = AnalyticsRepository(session)
                lines = repo.list_active_counting_lines(self.orchestrator.camera_id)
                if lines:
                    primary = lines[0]
                    if line_coords is not None:
                        if not isinstance(line_coords, list) or len(line_coords) != 2:
                            raise ConfigValidationError(
                                "line_coordinates must contain exactly 2 points."
                            )
                        primary.coordinates = [
                            {"x": int(line_coords[0]["x"]), "y": int(line_coords[0]["y"])},
                            {"x": int(line_coords[1]["x"]), "y": int(line_coords[1]["y"])},
                        ]
                    if in_dir is not None:
                        if in_dir not in {"positive", "negative"}:
                            raise ConfigValidationError(
                                "in_direction must be 'positive' or 'negative'."
                            )
                        primary.in_direction = str(in_dir)
                    session.flush()
                    updated_specs = [counting_line_row_to_spec(r) for r in lines]

        # Propagate updated thresholds/lines to live detector/counter if supported
        det_cfg = getattr(self.orchestrator.detector, "config", None)
        if det_cfg is not None and hasattr(self.orchestrator.detector, "config"):
            base = load_model_config(self.repo_root / "configs" / "model.yaml")
            from dataclasses import replace

            self.orchestrator.detector.config = replace(  # type: ignore[attr-defined]
                base,
                conf_threshold=conf,
                iou_threshold=iou,
                half=False,
            )
        if updated_specs:
            self.orchestrator.counter = VirtualLineCounter(updated_specs)

        return {
            "status": "updated",
            "conf_threshold": conf,
            "iou_threshold": iou,
            "half": False,
        }

    def trigger_training(
        self,
        *,
        scale: str = "yolov8s",
        epochs: int = 50,
        batch: int = 8,
        profile: str = "campus_lighting",
        dry_run: bool = False,
        synchronous: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Acquire GTX 1080 GPU mutex (`409` if busy) and launch `FP32` (`amp=False`) training."""
        import train as train_cli

        if not self.training_lock.acquire(blocking=False):
            return (
                False,
                {
                    "status": "busy",
                    "error": "A GPU training job is already running on GTX 1080.",
                },
            )

        try:
            # Validate FP32 kwargs upfront before spawning background worker
            train_cli.build_train_kwargs(
                scale=scale,
                data_yaml="data/datasets/campus6/data.yaml",
                epochs=int(epochs),
                batch=int(batch),
                profile=profile,
                amp=False,
                half=False,
                repo_root=self.repo_root,
            )
        except Exception:
            self.training_lock.release()
            raise

        cli_args = [
            "--scale",
            scale,
            "--epochs",
            str(int(epochs)),
            "--batch",
            str(int(batch)),
            "--profile",
            str(profile),
            "--repo-root",
            str(self.repo_root),
            "--database-url",
            self.database_url,
        ]
        if dry_run:
            cli_args.append("--dry-run")

        with self._state_lock:
            self._training_state = {
                "status": "running",
                "scale": scale,
                "epochs": int(epochs),
                "dry_run": bool(dry_run),
                "updated_at": utcnow().isoformat(),
                "error": None,
            }

        def _run_job() -> None:
            try:
                train_cli.main(cli_args)
                with self._state_lock:
                    self._training_state = {
                        "status": "completed",
                        "scale": scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": None,
                    }
            except Exception as exc:
                logger.error("Training job failed: %s", exc)
                with self._state_lock:
                    self._training_state = {
                        "status": "failed",
                        "scale": scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": str(exc),
                    }
            finally:
                self.training_lock.release()

        if synchronous:
            _run_job()
            with self._state_lock:
                return True, dict(self._training_state)

        t = threading.Thread(target=_run_job, name="cva-train-worker", daemon=True)
        self._training_thread = t
        t.start()
        return (
            True,
            {
                "status": "started",
                "scale": scale,
                "epochs": int(epochs),
                "dry_run": bool(dry_run),
            },
        )

    def load_benchmark_context(self) -> dict[str, Any]:
        """Fetch recent `EvaluationRun`, `ModelVersion`, and `v_count_validations` rows."""
        with session_scope(self.session_factory) as session:
            models = session.scalars(
                select(ModelVersion).order_by(ModelVersion.model_id.desc())
            ).all()
            eval_runs = session.scalars(
                select(EvaluationRun).order_by(EvaluationRun.run_id.desc()).limit(25)
            ).all()
            try:
                val_rows = session.execute(
                    text(
                        "SELECT run_id, class_id, direction, manual_ground_truth_count, "
                        "system_output_count, accuracy_pct "
                        "FROM v_count_validations ORDER BY validation_id DESC LIMIT 30"
                    )
                ).mappings().all()
                count_validations = [dict(r) for r in val_rows]
            except Exception:
                count_validations = []

            return {
                "models": [
                    {
                        "model_id": m.model_id,
                        "name": m.name,
                        "version": m.version,
                        "kind": m.kind,
                        "weights_path": m.weights_path,
                        "config": m.config or {},
                    }
                    for m in models
                ],
                "eval_runs": [
                    {
                        "run_id": r.run_id,
                        "experiment_code": r.experiment_code,
                        "clip_ref": r.clip_ref,
                        "precision": r.precision,
                        "recall": r.recall,
                        "f1_score": r.f1_score,
                        "map_50": r.map_50,
                        "map_50_95": r.map_50_95,
                        "mota": r.mota,
                        "idf1": r.idf1,
                        "id_switch_rate": r.id_switch_rate,
                        "avg_fps": r.avg_fps,
                        "latency_ms": r.latency_ms,
                        "run_at": r.run_at.isoformat(),
                    }
                    for r in eval_runs
                ],
                "count_validations": count_validations,
                "routing_ctx": self.get_model_routing_context(),
                "available_clips": self.list_available_clips(),
            }

    def load_settings_context(self) -> dict[str, Any]:
        """Fetch active camera, counting lines, detector config, and recent pipeline runs."""
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(self.orchestrator.camera_id)
            lines = repo.list_active_counting_lines(self.orchestrator.camera_id)
            det = session.get(ModelVersion, self.orchestrator.detector_model_id)
            runs = session.scalars(
                select(PipelineRun).order_by(PipelineRun.run_id.desc()).limit(10)
            ).all()

            det_cfg = dict((det.config if det is not None else None) or {})
            return {
                "camera": {
                    "camera_id": cam.camera_id if cam else self.orchestrator.camera_id,
                    "name": cam.name if cam else self.orchestrator.camera_name,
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
                "routing_ctx": self.get_model_routing_context(),
            }

    def get_model_routing_context(self) -> dict[str, Any]:
        """Return 4-slot YOLOv8 routing, CCTV FPS profile, photometric filter, and detector models."""
        lc = self.lifecycle_config
        with session_scope(self.session_factory) as session:
            detectors = session.scalars(
                select(ModelVersion)
                .where(ModelVersion.kind == "detector")
                .order_by(ModelVersion.model_id.desc())
            ).all()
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
            or self.orchestrator.detector_model_id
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
                "min_counting_accuracy_pct": lc.promotion_gates.min_counting_accuracy_pct,
                "min_live_fps": lc.promotion_gates.min_live_fps,
            },
            "detector_models": det_list,
        }

    def update_model_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate & persist 4-slot YOLOv8 routing + FPS/photometric settings (`[REQ-CVA-20]`)."""
        from dataclasses import replace

        curr = self.lifecycle_config
        pre_ann = str(
            payload.get("pre_annotation_model", curr.model_routing.pre_annotation_model)
        ).strip().lower()
        if pre_ann.endswith(".pt"):
            pre_ann = pre_ann[:-3]
        train_scale = str(
            payload.get("training_base_scale", curr.model_routing.training_base_scale)
        ).strip().lower()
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
        with session_scope(self.session_factory) as session:
            if eval_id is not None:
                ev_m = session.get(ModelVersion, eval_id)
                if ev_m is None or ev_m.kind != "detector":
                    raise ConfigValidationError(
                        f"evaluation_candidate_model_id={eval_id} not found."
                    )
            if active_id is not None:
                act_m = session.get(ModelVersion, active_id)
                if act_m is None or act_m.kind != "detector":
                    raise ConfigValidationError(
                        f"active_live_detector_model_id={active_id} not found."
                    )
                is_certified = bool((act_m.config or {}).get("gate_certified", False))
                if (
                    curr.promotion_gates.require_passing_gate
                    and not is_certified
                    and not force_promote
                    and active_id != self.orchestrator.detector_model_id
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
        )
        save_lifecycle_config(new_lc, self.repo_root / "configs" / "lifecycle.yaml")
        self.lifecycle_config = new_lc

        # Update live pipeline photometric & FPS tracker settings
        self.orchestrator.photometric = PhotometricPreconditioner.from_config(new_photo)
        self.orchestrator.min_box_area_px = new_photo.min_box_area_px
        self.orchestrator.max_aspect_ratio = new_photo.max_aspect_ratio
        trk_yaml = self.repo_root / "configs" / "tracking.yaml"
        base_trk = load_tracker_config(trk_yaml) if trk_yaml.is_file() else None
        self.orchestrator.tracker = ByteTrackerWrapper.from_camera_fps(
            base_trk,
            native_fps=new_fps.native_fps,
            lost_hold_seconds=new_fps.lost_hold_seconds,
        )

        # Hot-swap live detector when active_live_detector_model_id is assigned
        if promoted_det_row is not None:
            if self._detector_override is not None:
                next_det: DetectorProtocol = self._detector_override
            else:
                base_mcfg = load_model_config(self.repo_root / "configs" / "model.yaml")
                next_det = YOLODetector(
                    replace(
                        base_mcfg,
                        scale=promoted_det_row["scale"],
                        weights_path=promoted_det_row["weights_path"],
                        half=False,
                    ),
                    repo_root=self.repo_root,
                )
            self.orchestrator.swap_detector(
                detector=next_det,
                detector_model_id=promoted_det_row["model_id"],
            )

        ctx = self.get_model_routing_context()
        return {"status": "updated", **ctx}

    def run_testing_gates(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute the 4-Gate Testing Suite (`T1..T4`) on a candidate `ModelVersion`."""
        from dataclasses import replace

        raw_det_id = (
            payload.get("detector_model_id")
            or self.lifecycle_config.model_routing.evaluation_candidate_model_id
            or self.orchestrator.detector_model_id
        )
        det_id = int(raw_det_id)

        with session_scope(self.session_factory) as session:
            det_row = session.get(ModelVersion, det_id)
            if det_row is None or det_row.kind != "detector":
                raise ConfigValidationError(f"Detector model_id={det_id} not found.")
            det_scale = det_row.name if det_row.name in VALID_YOLO_SCALES else "yolov8s"
            det_weights = det_row.weights_path or f"models/weights/{det_scale}.pt"

        if self._detector_override is not None:
            detector: DetectorProtocol = self._detector_override
        else:
            base_mcfg = load_model_config(self.repo_root / "configs" / "model.yaml")
            detector = YOLODetector(
                replace(base_mcfg, scale=det_scale, weights_path=det_weights, half=False),
                repo_root=self.repo_root,
            )

        clip_ref = str(payload.get("clip_ref") or "").strip() or None
        if clip_ref is None:
            clips = self.list_available_clips()
            clip_ref = clips[0] if clips else None

        native_fps = float(
            payload.get("native_fps") or self.lifecycle_config.fps_profile.native_fps
        )
        raw_expected = payload.get("expected_counts") or []
        expected_map: dict[tuple[int, str], int] | None = None
        if isinstance(raw_expected, list) and raw_expected:
            expected_map = {}
            for item in raw_expected:
                cid = int(item["class_id"])
                direction = str(item["direction"]).upper()
                expected_map[(cid, direction)] = int(item["gt"])

        runner = GateEvaluationRunner(
            session_factory=self.session_factory,
            repo_root=self.repo_root,
            promotion_thresholds=self.lifecycle_config.promotion_gates,
        )
        return runner.run_all_gates(
            detector=detector,
            detector_model_id=det_id,
            tracker_model_id=self.orchestrator.tracker_model_id,
            camera_id=self.orchestrator.camera_id,
            expected_counts=expected_map,
            clip_ref=clip_ref,
            native_fps=native_fps,
        )

    def load_dataset_studio_context(self) -> dict[str, Any]:
        """Return cached 6-Point Dataset Health Profile + 8-Menu & Three Cautions metadata in < 5 ms."""
        ds_dir = self.repo_root / "data" / "datasets" / "campus6"
        report_path = ds_dir / "profile_report.json"
        has_cached_report = False
        profile: dict[str, Any] | None = None

        if report_path.is_file():
            try:
                profile = json.loads(report_path.read_text(encoding="utf-8"))
                has_cached_report = True
            except Exception as exc:
                logger.warning("Failed to parse cached profile_report.json: %s", exc)

        if profile is None:
            splits_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
            for sp_name in ("train", "val", "test"):
                sp_file = ds_dir / "splits" / f"{sp_name}.txt"
                if sp_file.is_file():
                    splits_counts[sp_name] = sum(
                        1 for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()
                    )
            zero_classes = {cname: 0 for cname in EXPECTED_CAMPUS_CLASSES.values()}
            profile = {
                "generated_at_utc": None,
                "total_images": sum(splits_counts.values()),
                "total_boxes": 0,
                "splits": splits_counts,
                "class_distribution": {
                    "counts": dict(zero_classes),
                    "shares_pct": {cname: 0.0 for cname in EXPECTED_CAMPUS_CLASSES.values()},
                    "by_split": {sp: dict(zero_classes) for sp in ("train", "val", "test")},
                    "max_count": 0,
                    "min_count": 0,
                    "imbalance_ratio": 0.0,
                    "rare_classes": ["bicycle", "motorcycle"],
                },
                "empty_label_images": {
                    "total": 0,
                    "pct": 0.0,
                    "by_split": {"train": 0, "val": 0, "test": 0},
                },
                "box_size_distribution": {
                    "small": 0,
                    "medium": 0,
                    "large": 0,
                    "by_class": {
                        cname: {"small": 0, "medium": 0, "large": 0}
                        for cname in EXPECTED_CAMPUS_CLASSES.values()
                    },
                },
                "per_session_counts": [],
                "near_duplicates": {
                    "max_hamming": 4,
                    "session_split_overlaps": [],
                    "cross_split_pairs": [],
                },
                "annotation_issues": {
                    "total": 0,
                    "counts_by_type": {},
                    "items": [],
                },
            }

        version_registry: list[dict[str, str]] = []
        readme_path = self.repo_root / "data" / "README.md"
        if readme_path.is_file():
            in_reg = False
            for ln in readme_path.read_text(encoding="utf-8").splitlines():
                stripped = ln.strip()
                if stripped.startswith("## Frozen Dataset Version Registry"):
                    in_reg = True
                    continue
                if in_reg:
                    if stripped.startswith("## "):
                        break
                    if stripped.startswith("|") and "Project Name" not in stripped and ":---" not in stripped:
                        cells = [c.strip().strip("`") for c in stripped.strip("|").split("|")]
                        if len(cells) >= 6:
                            version_registry.append(
                                {
                                    "project_name": cells[0],
                                    "version": cells[1],
                                    "preprocess": cells[2],
                                    "images": cells[3],
                                    "boxes": cells[4],
                                    "exported_utc": cells[5],
                                }
                            )

        return {
            "dataset_path": "data/datasets/campus6",
            "has_cached_report": has_cached_report,
            "splits": profile.get("splits", {"train": 0, "val": 0, "test": 0}),
            "profile": profile,
            "menus_reference": list(MENUS_REFERENCE),
            "three_cautions": list(THREE_CAUTIONS),
            "version_registry": version_registry,
        }

    def list_vault_assets(
        self,
        category: str = "raw_videos",
        *,
        page: int = 1,
        per_page: int = 24,
        q: str = "",
    ) -> dict[str, Any]:
        """Return paginated project Data Vault items enriched with DB detector metadata."""
        db_models: list[dict[str, Any]] | None = None
        if category == "trained_models":
            db_models = self.get_model_routing_context().get("detector_models", [])
        return self.vault.list_assets(
            category,
            page=page,
            per_page=per_page,
            q=q,
            db_models=db_models,
        )

    def list_available_clips(self) -> list[str]:
        """Return repo-relative video clips under `data/raw/` (uploads newest first, then records)."""
        raw_dir = self.repo_root / "data" / "raw"
        if not raw_dir.is_dir():
            return []
        allowed = set(VALID_VIDEO_FILE_EXTS)
        uploads_dir = raw_dir / "uploads"
        records_dir = raw_dir / "video_records"

        up_clips: list[Path] = []
        if uploads_dir.is_dir():
            up_clips = sorted(
                (
                    p
                    for p in uploads_dir.rglob("*")
                    if p.is_file()
                    and not p.name.startswith("._tmp_")
                    and p.suffix.lower() in allowed
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )

        rec_clips: list[Path] = []
        if records_dir.is_dir():
            rec_clips = sorted(
                p
                for p in records_dir.rglob("*")
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in allowed
            )

        other_clips = sorted(
            p
            for p in raw_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in allowed
            and p not in up_clips
            and p not in rec_clips
        )
        merged = (up_clips + rec_clips + other_clips)[:100]
        return [
            p.resolve().relative_to(self.repo_root.resolve()).as_posix()
            for p in merged
        ]

    def shutdown(self) -> None:
        """Stop background workers cleanly on app teardown."""
        self.stop_video_stream()
        t_train = self._training_thread
        if t_train is not None and t_train.is_alive():
            t_train.join(timeout=2.0)
