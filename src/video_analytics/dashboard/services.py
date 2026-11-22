"""Background pipeline worker, standby/live MJPEG generator, CSV exporter, and GTX 1080 GPU lock."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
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
from video_analytics.common.process_lock import is_pid_running as _is_pid_running
from video_analytics.counting.virtual_line import VirtualLineCounter
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.curation import (
    MENUS_REFERENCE,
    THREE_CAUTIONS,
    freeze_dataset_version,
    validate_split_anti_leakage,
)
from video_analytics.dataset.cvat_bridge import (
    CvatBridge,
    compute_double_annotation_iaa,
    compute_prelabel_qa_metrics,
    import_cvat_yolo_zip,
    prelabel_task_frames,
)
from video_analytics.dataset.vault import DataVaultService, probe_video_clip
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.evaluation.gate_runner import GateEvaluationRunner
from video_analytics.evaluation.thesis_export import summarize_experiment_runs
from video_analytics.pipeline.orchestrator import (
    PipelineOrchestrator,
    counting_line_row_to_spec,
)
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper
from video_analytics.storage.models import (
    AnnotationTask,
    Camera,
    CountingLine,
    Dataset,
    DatasetSplit,
    EvaluationRun,
    ModelVersion,
    PipelineRun,
    Role,
    TrainingJob,
    User,
    VideoClip,
    VideoSession,
    utcnow,
)
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope

logger = get_logger("dashboard.services")

_SCALE_TO_SHORT = {
    "n": "n",
    "s": "s",
    "m": "m",
    "yolov8n": "n",
    "yolov8s": "s",
    "yolov8m": "m",
}
_SCALE_TO_YOLO = {
    "n": "yolov8n",
    "s": "yolov8s",
    "m": "yolov8m",
    "yolov8n": "yolov8n",
    "yolov8s": "yolov8s",
    "yolov8m": "yolov8m",
}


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
        self._pre_annotator_override = pre_annotator_override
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
        self._training_proc: subprocess.Popen[str] | None = None
        self._training_state: dict[str, Any] = {
            "status": "idle",
            "job_id": None,
            "run_dir": None,
            "scale": None,
            "epochs": None,
            "dry_run": None,
            "updated_at": utcnow().isoformat(),
            "error": None,
        }
        self._standby_cache: dict[tuple[str, str], bytes] = {}
        self.recover_orphaned_training_jobs()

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

    def _apply_counting_line_updates(
        self,
        session: Session,
        *,
        line_coords: Any = None,
        in_dir: Any = None,
    ) -> list[CountingLineSpec]:
        """Validate and persist primary virtual counting-line coords/direction for this camera."""
        if line_coords is None and in_dir is None:
            return []
        repo = AnalyticsRepository(session)
        lines = repo.list_active_counting_lines(self.orchestrator.camera_id)
        if not lines:
            return []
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
        return [counting_line_row_to_spec(r) for r in lines]

    def update_counting_lines(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Operator/Admin endpoint updating active virtual gate line coords and IN direction."""
        line_coords = payload.get("line_coordinates")
        in_dir = payload.get("in_direction")
        if line_coords is None and in_dir is None and isinstance(payload.get("lines"), list) and payload["lines"]:
            first_line = payload["lines"][0]
            if isinstance(first_line, dict):
                line_coords = first_line.get("coordinates") or first_line.get("line_coordinates")
                in_dir = first_line.get("in_direction")
        if line_coords is None and in_dir is None:
            raise ConfigValidationError("Provide line_coordinates or in_direction.")
        with session_scope(self.session_factory) as session:
            updated_specs = self._apply_counting_line_updates(
                session, line_coords=line_coords, in_dir=in_dir
            )
        if updated_specs:
            self.orchestrator.counter = VirtualLineCounter(
                updated_specs,
                min_track_frames=getattr(self.orchestrator.counter, "min_track_frames", 2),
            )
        return {"status": "updated", "lines": len(updated_specs)}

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

            updated_specs = self._apply_counting_line_updates(
                session, line_coords=line_coords, in_dir=in_dir
            )

        # Propagate updated thresholds/lines to live detector/counter while preserving promoted model & hysteresis
        det_cfg = getattr(self.orchestrator.detector, "config", None)
        if det_cfg is not None and hasattr(self.orchestrator.detector, "config"):
            from dataclasses import replace

            self.orchestrator.detector.config = replace(  # type: ignore[attr-defined]
                det_cfg,
                conf_threshold=conf,
                iou_threshold=iou,
                half=False,
            )
        if updated_specs:
            self.orchestrator.counter = VirtualLineCounter(
                updated_specs,
                min_track_frames=getattr(self.orchestrator.counter, "min_track_frames", 2),
            )

        return {
            "status": "updated",
            "conf_threshold": conf,
            "iou_threshold": iou,
            "half": False,
        }

    def recover_orphaned_training_jobs(self) -> list[int]:
        """Mark stale `running` TrainingJobs whose OS PID is dead as `failed` on startup."""
        recovered: list[int] = []
        with session_scope(self.session_factory) as session:
            running_jobs = session.scalars(
                select(TrainingJob).where(TrainingJob.status == "running")
            ).all()
            repo = AnalyticsRepository(session)
            for job in running_jobs:
                if not _is_pid_running(job.pid):
                    repo.transition_training_job(
                        int(job.job_id),
                        status="failed",
                        error_message=(
                            f"Orphaned training job (pid={job.pid}) recovered as failed on startup."
                        ),
                    )
                    recovered.append(int(job.job_id))
        if recovered:
            logger.warning("Recovered orphaned training jobs on startup: %s", recovered)
        return recovered

    def list_training_jobs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent Domain 3 `TrainingJob` records for Models -> Training UI."""
        with session_scope(self.session_factory) as session:
            jobs = session.scalars(
                select(TrainingJob).order_by(TrainingJob.job_id.desc()).limit(limit)
            ).all()
            return [
                {
                    "job_id": int(j.job_id),
                    "dataset_id": int(j.dataset_id),
                    "scale": j.scale,
                    "yolo_scale": _SCALE_TO_YOLO.get(j.scale, f"yolov8{j.scale}"),
                    "epochs": int(j.epochs),
                    "imgsz": int(j.imgsz),
                    "batch": int(j.batch),
                    "seed": int(j.seed),
                    "rect": bool(j.rect),
                    "amp": bool(j.amp),
                    "half": bool(j.half),
                    "status": j.status,
                    "pid": j.pid,
                    "run_dir": j.run_dir,
                    "results_csv_path": j.results_csv_path,
                    "git_commit": j.git_commit,
                    "config_hash": j.config_hash,
                    "started_at": j.started_at.isoformat() if j.started_at else None,
                    "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                    "error_message": j.error_message,
                }
                for j in jobs
            ]

    def get_training_curves(self, job_id: int) -> dict[str, Any]:
        """Parse Ultralytics `results.csv` into loss & mAP epoch curves for `job_id`."""
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, int(job_id))
            if job is None:
                raise ValueError(f"TrainingJob job_id={job_id} not found.")
            status = job.status
            run_dir = job.run_dir
            csv_rel = job.results_csv_path or f"{run_dir}/results.csv"

        csv_path = (self.repo_root / csv_rel).resolve()
        epochs_list: list[int] = []
        box_loss_list: list[float] = []
        cls_loss_list: list[float] = []
        dfl_loss_list: list[float] = []
        map50_list: list[float] = []
        map50_95_list: list[float] = []
        precision_list: list[float] = []
        recall_list: list[float] = []

        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    cleaned = {
                        str(k).strip(): str(v).strip()
                        for k, v in row.items()
                        if k is not None and v is not None
                    }
                    if not cleaned.get("epoch"):
                        continue
                    try:
                        epochs_list.append(int(float(cleaned["epoch"])))
                    except ValueError:
                        continue
                    for key, target in (
                        ("train/box_loss", box_loss_list),
                        ("train/cls_loss", cls_loss_list),
                        ("train/dfl_loss", dfl_loss_list),
                        ("metrics/mAP50(B)", map50_list),
                        ("metrics/mAP50-95(B)", map50_95_list),
                        ("metrics/precision(B)", precision_list),
                        ("metrics/recall(B)", recall_list),
                    ):
                        if key in cleaned and cleaned[key] != "":
                            try:
                                target.append(float(cleaned[key]))
                            except ValueError:
                                pass

        return {
            "job_id": int(job_id),
            "status": status,
            "run_dir": run_dir,
            "results_csv_path": csv_rel,
            "epochs": epochs_list,
            "box_loss": box_loss_list,
            "cls_loss": cls_loss_list,
            "dfl_loss": dfl_loss_list,
            "map50": map50_list,
            "map50_95": map50_95_list,
            "precision": precision_list,
            "recall": recall_list,
        }

    def trigger_training(
        self,
        *,
        scale: str = "yolov8s",
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 8,
        seed: int = 42,
        rect: bool = True,
        profile: str = "campus_lighting",
        dataset_id: int | None = None,
        base_model_id: int | None = None,
        created_by: int | None = None,
        dry_run: bool = False,
        synchronous: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Acquire GTX 1080 GPU mutex (`409` if busy) and launch isolated `FP32` (`amp=False`) training."""
        import train as train_cli

        short_scale = _SCALE_TO_SHORT.get(scale)
        yolo_scale = _SCALE_TO_YOLO.get(scale)
        if short_scale is None or yolo_scale is None:
            raise ValueError(f"Unsupported YOLOv8 scale {scale!r}; expected n/s/m or yolov8n/s/m.")

        if not self.training_lock.acquire(blocking=False):
            return (
                False,
                {
                    "status": "busy",
                    "error": "A GPU training job is already running on GTX 1080.",
                },
            )

        # Legacy unlinked dry-run path preserved when dataset_id is not supplied
        if dataset_id is None:
            try:
                train_cli.build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml="data/datasets/campus6/data.yaml",
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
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
                yolo_scale,
                "--epochs",
                str(int(epochs)),
                "--imgsz",
                str(int(imgsz)),
                "--batch",
                str(int(batch)),
                "--seed",
                str(int(seed)),
                "--rect" if rect else "--no-rect",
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
                    "job_id": None,
                    "run_dir": None,
                    "scale": yolo_scale,
                    "epochs": int(epochs),
                    "dry_run": bool(dry_run),
                    "updated_at": utcnow().isoformat(),
                    "error": None,
                }

            def _run_legacy_job() -> None:
                try:
                    train_cli.main(cli_args)
                    with self._state_lock:
                        self._training_state = {
                            "status": "completed",
                            "job_id": None,
                            "run_dir": None,
                            "scale": yolo_scale,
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
                            "job_id": None,
                            "run_dir": None,
                            "scale": yolo_scale,
                            "epochs": int(epochs),
                            "dry_run": bool(dry_run),
                            "updated_at": utcnow().isoformat(),
                            "error": str(exc),
                        }
                finally:
                    self.training_lock.release()

            if synchronous:
                _run_legacy_job()
                with self._state_lock:
                    return True, dict(self._training_state)

            t = threading.Thread(target=_run_legacy_job, name="cva-train-worker", daemon=True)
            self._training_thread = t
            t.start()
            return (
                True,
                {
                    "status": "started",
                    "scale": yolo_scale,
                    "epochs": int(epochs),
                    "dry_run": bool(dry_run),
                },
            )

        # SPEC-005 isolated subprocess path bound to a frozen Dataset + TrainingJob row
        try:
            with session_scope(self.session_factory) as session:
                active_id = session.scalar(
                    select(TrainingJob.job_id).where(TrainingJob.status == "running")
                )
                if active_id is not None:
                    self.training_lock.release()
                    return (
                        False,
                        {
                            "status": "busy",
                            "error": f"Training job {active_id} is already running on GTX 1080.",
                        },
                    )
                ds = session.get(Dataset, int(dataset_id))
                if ds is None or ds.deleted_at is not None:
                    raise ValueError(f"dataset_id={dataset_id} not found")
                if ds.status != "frozen":
                    raise ValueError(
                        f"dataset_id={dataset_id} must be 'frozen' before training, got {ds.status!r}"
                    )
                rel_data_yaml = ds.data_yaml_path
                manifest_sha256 = ds.manifest_sha256

                kwargs = train_cli.build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml=rel_data_yaml,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    profile=profile,
                    amp=False,
                    half=False,
                    repo_root=self.repo_root,
                )
                config_hash = train_cli.compute_training_config_hash(
                    {
                        "scale": yolo_scale,
                        "data_yaml": rel_data_yaml,
                        "manifest_sha256": manifest_sha256,
                        "epochs": int(epochs),
                        "imgsz": int(imgsz),
                        "batch": int(batch),
                        "seed": int(seed),
                        "rect": bool(rect),
                        "amp": False,
                        "half": False,
                        "profile": profile,
                    }
                )
                git_commit = train_cli.resolve_git_commit(self.repo_root)
                repo = AnalyticsRepository(session)
                job = repo.create_training_job(
                    dataset_id=int(dataset_id),
                    base_model_id=base_model_id,
                    created_by=created_by,
                    scale=short_scale,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    amp=False,
                    half=False,
                    status="running",
                    run_dir=f"models/training/pending_{uuid.uuid4().hex[:12]}",
                    git_commit=git_commit,
                    config_hash=config_hash,
                )
                job.run_dir = f"models/training/job_{int(job.job_id)}"
                session.flush()
                job_id = int(job.job_id)
                run_dir = job.run_dir
        except Exception:
            if self.training_lock.locked():
                self.training_lock.release()
            raise

        run_root = self.repo_root / run_dir
        run_root.mkdir(parents=True, exist_ok=True)
        script_path = self.repo_root / "scripts" / "train.py"
        if not script_path.is_file():
            script_path = Path(__file__).resolve().parents[3] / "scripts" / "train.py"

        cmd = [
            sys.executable,
            str(script_path),
            "--scale",
            yolo_scale,
            "--dataset-id",
            str(int(dataset_id)),
            "--job-id",
            str(job_id),
            "--epochs",
            str(int(epochs)),
            "--imgsz",
            str(int(imgsz)),
            "--batch",
            str(int(batch)),
            "--seed",
            str(int(seed)),
            "--rect" if rect else "--no-rect",
            "--run-dir",
            run_dir,
            "--git-commit",
            git_commit,
            "--profile",
            str(profile),
            "--repo-root",
            str(self.repo_root),
            "--database-url",
            self.database_url,
        ]
        if dry_run:
            cmd.append("--dry-run")

        env = os.environ.copy()
        real_src_dir = str(Path(__file__).resolve().parents[3] / "src")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{real_src_dir}{os.pathsep}{existing_pp}" if existing_pp else real_src_dir
        )

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self._training_proc = proc
            with session_scope(self.session_factory) as session:
                jr = session.get(TrainingJob, job_id)
                if jr is not None:
                    jr.pid = int(proc.pid)
        except Exception as exc:
            with session_scope(self.session_factory) as session:
                jr = session.get(TrainingJob, job_id)
                if jr is not None and jr.status == "running":
                    jr.status = "failed"
                    jr.error_message = str(exc)
                    jr.finished_at = utcnow()
            self._training_proc = None
            self.training_lock.release()
            raise

        with self._state_lock:
            self._training_state = {
                "status": "running",
                "job_id": job_id,
                "run_dir": run_dir,
                "pid": int(proc.pid),
                "scale": yolo_scale,
                "epochs": int(epochs),
                "dry_run": bool(dry_run),
                "updated_at": utcnow().isoformat(),
                "error": None,
            }

        def _finalize_subprocess() -> None:
            rc = -1
            output_text = ""
            try:
                stdout_data, _ = proc.communicate()
                output_text = stdout_data or ""
                rc = int(proc.returncode or 0)
                try:
                    (run_root / "train.log").write_text(output_text, encoding="utf-8")
                except OSError:
                    pass

                err_tail = output_text.strip()[-1000:] if output_text.strip() else None
                with session_scope(self.session_factory) as session:
                    repo = AnalyticsRepository(session)
                    jr = session.get(TrainingJob, job_id)
                    if jr is not None and jr.status == "running":
                        if rc == 0:
                            repo.transition_training_job(
                                job_id,
                                status="completed",
                                results_csv_path=(
                                    f"{run_dir}/results.csv"
                                    if (run_root / "results.csv").is_file()
                                    else None
                                ),
                            )
                        else:
                            repo.transition_training_job(
                                job_id,
                                status="failed",
                                error_message=err_tail or f"train.py exited with code {rc}",
                            )

                with self._state_lock:
                    self._training_state = {
                        "status": "completed" if rc == 0 else "failed",
                        "job_id": job_id,
                        "run_dir": run_dir,
                        "pid": int(proc.pid),
                        "scale": yolo_scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": None if rc == 0 else (err_tail or f"Exit code {rc}"),
                    }
            except Exception as exc:
                logger.error("Subprocess training monitor error: %s", exc)
                with session_scope(self.session_factory) as session:
                    jr = session.get(TrainingJob, job_id)
                    if jr is not None and jr.status == "running":
                        jr.status = "failed"
                        jr.error_message = str(exc)
                        jr.finished_at = utcnow()
                with self._state_lock:
                    self._training_state = {
                        "status": "failed",
                        "job_id": job_id,
                        "run_dir": run_dir,
                        "scale": yolo_scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": str(exc),
                    }
            finally:
                self._training_proc = None
                if self.training_lock.locked():
                    self.training_lock.release()

        if synchronous:
            _finalize_subprocess()
            with self._state_lock:
                state = dict(self._training_state)
            return state["status"] == "completed", state

        t = threading.Thread(target=_finalize_subprocess, name="cva-train-worker", daemon=True)
        self._training_thread = t
        t.start()
        return (
            True,
            {
                "status": "started",
                "job_id": job_id,
                "run_dir": run_dir,
                "pid": int(proc.pid),
                "scale": yolo_scale,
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

        raw_seq_gt = payload.get("sequence_gt_tracks")
        seq_gt_tracks: list[list[tuple[int, int, tuple[float, float, float, float]]]] | None = None
        if isinstance(raw_seq_gt, list) and raw_seq_gt:
            seq_gt_tracks = [
                [
                    (
                        int(item[0]),
                        int(item[1]),
                        (
                            float(item[2][0]),
                            float(item[2][1]),
                            float(item[2][2]),
                            float(item[2][3]),
                        ),
                    )
                    for item in frame_items
                ]
                for frame_items in raw_seq_gt
            ]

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
            sequence_gt_tracks=seq_gt_tracks,
            expected_counts=expected_map,
            clip_ref=clip_ref,
            native_fps=native_fps,
            photometric=self.orchestrator.photometric,
            roi_polygon_norm=self.orchestrator.roi_polygon_norm,
            min_box_area_px=self.orchestrator.min_box_area_px,
            max_aspect_ratio=self.orchestrator.max_aspect_ratio,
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

    # ------------------------------------------------------------------
    # SPEC-005 Domain 2 & 3 Services (Sessions, Datasets, CVAT, Experiments, Admin)
    # ------------------------------------------------------------------
    def _resolve_repo_rel_path(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw or ".." in Path(raw).parts:
            raise ConfigValidationError(f"Unsafe or non-relative path: {rel_path!r}")
        resolved = (self.repo_root / raw).resolve()
        try:
            resolved.relative_to(self.repo_root.resolve())
        except ValueError as exc:
            raise ConfigValidationError(f"Path escapes repository root: {rel_path!r}") from exc
        return resolved

    def list_video_sessions_and_clips(self) -> list[dict[str, Any]]:
        """List Domain 2 `VideoSession` rows with associated `VideoClip` metadata."""
        with session_scope(self.session_factory) as session:
            sessions = session.scalars(
                select(VideoSession)
                .where(VideoSession.not_deleted())
                .order_by(VideoSession.session_id.desc())
            ).all()
            clips_by_sess: dict[int, list[VideoClip]] = {}
            for clip in session.scalars(
                select(VideoClip).order_by(VideoClip.clip_id.asc())
            ).all():
                clips_by_sess.setdefault(int(clip.session_id), []).append(clip)

            return [
                {
                    "session_id": int(vs.session_id),
                    "session_code": vs.session_code,
                    "source_dir": vs.source_dir,
                    "time_block": vs.time_block,
                    "condition_tag": vs.condition_tag,
                    "fps": vs.fps,
                    "start_time": vs.start_time.isoformat() if vs.start_time else None,
                    "clips": [
                        {
                            "clip_id": int(c.clip_id),
                            "file_path": c.file_path,
                            "sha256": c.sha256,
                            "fps": c.fps,
                            "duration_s": c.duration_s,
                            "width": c.width,
                            "height": c.height,
                            "frame_count": c.frame_count,
                        }
                        for c in clips_by_sess.get(int(vs.session_id), [])
                    ],
                }
                for vs in sessions
            ]

    def register_video_session_and_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register a `VideoSession` and optional OpenCV-probed `VideoClip`."""
        session_code = str(payload.get("session_code") or "").strip()
        source_dir = str(payload.get("source_dir") or "").strip().replace("\\", "/")
        clip_path = str(payload.get("clip_path") or "").strip().replace("\\", "/")
        if not session_code:
            raise ValueError("session_code is required.")
        if not source_dir and clip_path:
            source_dir = Path(clip_path).parent.as_posix()
        self._resolve_repo_rel_path(source_dir or "data/raw")

        clip_meta: dict[str, Any] | None = None
        if clip_path:
            abs_clip = self._resolve_repo_rel_path(clip_path)
            clip_meta = probe_video_clip(abs_clip)

        start_raw = payload.get("start_time")
        start_dt = (
            datetime.fromisoformat(str(start_raw))
            if start_raw
            else datetime.now(timezone.utc)
        )
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(self.orchestrator.camera_id)
            vs = repo.register_video_session(
                session_code=session_code,
                source_dir=source_dir,
                start_time=start_dt,
                camera_id=int(cam.camera_id) if cam is not None else None,
                fps=clip_meta["fps"] if clip_meta else None,
                resolution_width=clip_meta["width"] if clip_meta else None,
                resolution_height=clip_meta["height"] if clip_meta else None,
                time_block=(
                    str(payload["time_block"]).strip()
                    if payload.get("time_block")
                    else None
                ),
                condition_tag=(
                    str(payload["condition_tag"]).strip()
                    if payload.get("condition_tag")
                    else None
                ),
                notes=str(payload.get("notes") or "") or None,
            )
            clip_id: int | None = None
            if clip_meta is not None:
                clip = repo.register_video_clip(
                    session_id=int(vs.session_id),
                    file_path=clip_path,
                    sha256=clip_meta["sha256"],
                    fps=clip_meta["fps"],
                    duration_s=clip_meta["duration_s"],
                    width=clip_meta["width"],
                    height=clip_meta["height"],
                    frame_count=clip_meta["frame_count"],
                )
                clip_id = int(clip.clip_id)

            return {
                "session_id": int(vs.session_id),
                "clip_id": clip_id,
                "session_code": vs.session_code,
                "time_block": vs.time_block,
                "clip_meta": clip_meta,
            }

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all non-deleted Domain 2 `Dataset` versions with split counts."""
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(Dataset)
                .where(Dataset.not_deleted())
                .order_by(Dataset.dataset_id.desc())
            ).all()
            splits_map: dict[int, dict[str, int]] = {}
            for sp in session.scalars(select(DatasetSplit)).all():
                bucket = splits_map.setdefault(
                    int(sp.dataset_id), {"train": 0, "val": 0, "test": 0}
                )
                if sp.split_type in bucket:
                    bucket[sp.split_type] += 1

            return [
                {
                    "dataset_id": int(d.dataset_id),
                    "name": d.name,
                    "version": d.version,
                    "data_yaml_path": d.data_yaml_path,
                    "status": d.status,
                    "manifest_sha256": d.manifest_sha256,
                    "parent_dataset_id": d.parent_dataset_id,
                    "split_counts": splits_map.get(
                        int(d.dataset_id), {"train": 0, "val": 0, "test": 0}
                    ),
                    "frozen_at": d.frozen_at.isoformat() if d.frozen_at else None,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                }
                for d in rows
            ]

    def create_dataset_version(
        self, payload: dict[str, Any], *, created_by: int | None = None
    ) -> dict[str, Any]:
        """Create a mutable `draft` Dataset version record."""
        name = str(payload.get("name") or "campus6").strip()
        version = str(payload.get("version") or "").strip()
        data_yaml_path = str(
            payload.get("data_yaml_path") or "data/datasets/campus6/data.yaml"
        ).strip().replace("\\", "/")
        if not name or not version:
            raise ValueError("Dataset name and version are required.")
        self._resolve_repo_rel_path(data_yaml_path)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            ds = repo.create_dataset(
                name=name,
                version=version,
                data_yaml_path=data_yaml_path,
                created_by=created_by,
                parent_dataset_id=(
                    int(payload["parent_dataset_id"])
                    if payload.get("parent_dataset_id") is not None
                    else None
                ),
                split_seed=(
                    int(payload["split_seed"])
                    if payload.get("split_seed") is not None
                    else 42
                ),
                notes=str(payload.get("notes") or "") or None,
            )
            return {
                "dataset_id": int(ds.dataset_id),
                "name": ds.name,
                "version": ds.version,
                "status": ds.status,
                "data_yaml_path": ds.data_yaml_path,
            }

    def assign_dataset_splits(
        self, dataset_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Assign leakage-free session splits into DB and synchronize `splits/{train,val,test}.txt`."""
        assignments = payload.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise ValueError("'assignments' must be a non-empty list of session splits.")

        with session_scope(self.session_factory) as session:
            ds = session.get(Dataset, int(dataset_id))
            if ds is None or ds.deleted_at is not None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            if ds.status == "frozen":
                raise ValueError(f"dataset_id={dataset_id} is frozen and immutable")

            seen_sessions: dict[int, str] = {}
            seen_blocks: dict[str, str] = {}
            for item in assignments:
                raw_sid = item.get("session_id")
                sid = int(raw_sid) if raw_sid is not None else None
                split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
                if split_name not in {"train", "val", "test"}:
                    raise ValueError(f"Invalid split {split_name!r}")
                if sid is None:
                    if split_name != "train":
                        raise ValueError("session_id is required for val/test splits (web imagery restricted to train).")
                    continue
                vs = session.get(VideoSession, sid)
                if vs is None or vs.deleted_at is not None:
                    raise ValueError(f"session_id={sid} not found")
                if sid in seen_sessions and seen_sessions[sid] != split_name:
                    raise ValueError(
                        f"Session leakage blocked: session_id={sid} assigned to multiple splits"
                    )
                seen_sessions[sid] = split_name
                if vs.time_block:
                    if vs.time_block in seen_blocks and seen_blocks[vs.time_block] != split_name:
                        raise ValueError(
                            f"Time-block leakage blocked: {vs.time_block!r} assigned across splits"
                        )
                    seen_blocks[vs.time_block] = split_name

            # Clear draft splits for this dataset and insert validated assignments
            for old_row in session.scalars(
                select(DatasetSplit).where(DatasetSplit.dataset_id == int(dataset_id))
            ).all():
                session.delete(old_row)
            session.flush()

            ds_dir = (self.repo_root / ds.data_yaml_path).resolve().parent
            repo_resolved = self.repo_root.resolve()
            img_dir = ds_dir / "images"
            lbl_dir = ds_dir / "labels"
            splits_dir = ds_dir / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            ds_rel_base = ds_dir.relative_to(repo_resolved).as_posix()
            all_disk_imgs = (
                sorted(
                    p.resolve().relative_to(repo_resolved).as_posix()
                    for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                )
                if img_dir.is_dir()
                else []
            )

            split_paths: dict[str, list[str]] = {"train": [], "val": [], "test": []}
            summary: dict[str, int] = {"train": 0, "val": 0, "test": 0}
            seen_img_paths: set[str] = set()
            pending_rows: list[tuple[str, int | None, int | None, int | None, str | None, str]] = []

            def _normalize_item_img(raw_img: str) -> str:
                rel_norm = str(raw_img).replace("\\", "/").lstrip("/")
                if not rel_norm.startswith("data/"):
                    return f"{ds_rel_base}/images/{Path(rel_norm).name}"
                return rel_norm

            def _queue_split_image(
                split_name: str,
                rel_img: str,
                sid: int | None,
                clip_id: int | None,
                task_id: int | None,
                cond_tag: str | None,
            ) -> None:
                if rel_img in seen_img_paths:
                    return
                seen_img_paths.add(rel_img)
                split_paths[split_name].append(rel_img)
                pending_rows.append((split_name, sid, clip_id, task_id, cond_tag, rel_img))

            sess_meta: dict[int, tuple[str, int | None, int | None, str | None]] = {}
            for item in assignments:
                sid = int(item["session_id"]) if item.get("session_id") is not None else None
                split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
                clip_id = int(item["clip_id"]) if item.get("clip_id") is not None else None
                task_id = int(item["annotation_task_id"]) if item.get("annotation_task_id") is not None else None
                cond_tag = str(item["condition_tag"]).strip() if item.get("condition_tag") else None
                if sid is not None:
                    if cond_tag is None:
                        vs_row = session.get(VideoSession, sid)
                        cond_tag = vs_row.condition_tag if vs_row else None
                    sess_meta[sid] = (split_name, clip_id, task_id, cond_tag)

                explicit_imgs = item.get("images")
                if isinstance(explicit_imgs, list) and explicit_imgs:
                    for p_rel in explicit_imgs:
                        _queue_split_image(
                            split_name,
                            _normalize_item_img(str(p_rel)),
                            sid,
                            clip_id,
                            task_id,
                            cond_tag,
                        )
                summary[split_name] += max(0, int(item.get("image_count", 0)))

            # Single-session or disk-inferred fallback when explicit per-image lists are omitted
            if not pending_rows and all_disk_imgs:
                if len(seen_sessions) == 1:
                    only_sid = next(iter(seen_sessions))
                    only_split, c_id, t_id, cond_t = sess_meta[only_sid]
                    for rel_img in all_disk_imgs:
                        _queue_split_image(only_split, rel_img, only_sid, c_id, t_id, cond_t)
                else:
                    clip_rows = {
                        int(c.session_id): Path(c.file_path).stem
                        for c in session.scalars(select(VideoClip)).all()
                    }
                    first_sid = next(iter(seen_sessions)) if seen_sessions else None
                    for rel_img in all_disk_imgs:
                        matched_sid = None
                        for sid in seen_sessions:
                            cstem = clip_rows.get(sid, "")
                            if cstem and cstem in Path(rel_img).stem:
                                matched_sid = sid
                                break
                        chosen_sid = matched_sid if matched_sid is not None else first_sid
                        if chosen_sid is not None and chosen_sid in sess_meta:
                            sp_n, c_id, t_id, cond_t = sess_meta[chosen_sid]
                        else:
                            sp_n = str(assignments[0].get("split") or "train").strip().lower()
                            c_id, t_id, cond_t = None, None, None
                        _queue_split_image(sp_n, rel_img, chosen_sid, c_id, t_id, cond_t)

            for sp_name, sid, clip_id, task_id, cond_tag, rel_img in pending_rows:
                stem = Path(rel_img).stem
                lbl_abs = lbl_dir / f"{stem}.txt"
                rel_lbl = f"{ds_rel_base}/labels/{stem}.txt"
                lbl_sha = hashlib.sha256(lbl_abs.read_bytes()).hexdigest() if lbl_abs.is_file() else None
                session.add(
                    DatasetSplit(
                        dataset_id=int(dataset_id),
                        session_id=sid,
                        clip_id=clip_id,
                        annotation_task_id=task_id,
                        split_type=sp_name,
                        image_path=rel_img,
                        label_path=rel_lbl,
                        condition_tag=cond_tag,
                        label_sha256=lbl_sha,
                    )
                )

            for sp_name, entries in split_paths.items():
                if entries:
                    summary[sp_name] = max(summary[sp_name], len(entries))
                (splits_dir / f"{sp_name}.txt").write_text(
                    "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8"
                )
            session.flush()
            return {"dataset_id": int(dataset_id), "split_counts": summary}

    def freeze_dataset_record(
        self, dataset_id: int, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run anti-leakage + `dHash <= 4` checks, write manifest SHA-256, and freeze Dataset."""
        opts = payload or {}
        max_hamming = int(opts.get("max_hamming", 4))
        with session_scope(self.session_factory) as session:
            ds = session.get(Dataset, int(dataset_id))
            if ds is None or ds.deleted_at is not None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            ds_dir = (self.repo_root / ds.data_yaml_path).resolve().parent

            time_block_map: dict[str, str] = {}
            splits = session.scalars(
                select(DatasetSplit).where(DatasetSplit.dataset_id == int(dataset_id))
            ).all()
            if splits:
                sess_ids = {int(s.session_id) for s in splits}
                vs_map = {
                    int(vs.session_id): vs
                    for vs in session.scalars(
                        select(VideoSession).where(VideoSession.session_id.in_(sess_ids))
                    ).all()
                }
                for clip in session.scalars(
                    select(VideoClip).where(VideoClip.session_id.in_(sess_ids))
                ).all():
                    vs = vs_map.get(int(clip.session_id))
                    if vs and vs.time_block:
                        time_block_map[Path(clip.file_path).stem] = vs.time_block

            manifest = freeze_dataset_version(
                ds_dir,
                repo_root=self.repo_root,
                max_hamming=max_hamming,
                time_block_map=time_block_map or None,
            )
            repo = AnalyticsRepository(session)
            frozen_ds = repo.freeze_dataset(
                int(dataset_id),
                manifest_sha256=manifest["manifest_sha256"],
            )
            return {
                "dataset_id": int(frozen_ds.dataset_id),
                "status": frozen_ds.status,
                "manifest_sha256": frozen_ds.manifest_sha256,
                "total_images": manifest["total_images"],
                "splits": manifest["splits"],
                "frozen_at": frozen_ds.frozen_at.isoformat() if frozen_ds.frozen_at else None,
            }

    def list_annotation_tasks(self) -> list[dict[str, Any]]:
        """Return Domain 2 `AnnotationTask` rows with session/clip context."""
        with session_scope(self.session_factory) as session:
            tasks = session.scalars(
                select(AnnotationTask).order_by(AnnotationTask.task_id.desc())
            ).all()
            sess_map = {
                int(s.session_id): s.session_code
                for s in session.scalars(select(VideoSession)).all()
            }
            clip_map = {
                int(c.clip_id): c.file_path
                for c in session.scalars(select(VideoClip)).all()
            }
            return [
                {
                    "task_id": int(t.task_id),
                    "session_id": int(t.session_id),
                    "session_code": sess_map.get(int(t.session_id), f"#{t.session_id}"),
                    "clip_id": int(t.clip_id),
                    "clip_path": clip_map.get(int(t.clip_id), ""),
                    "dataset_id": t.dataset_id,
                    "split_purpose": t.split_purpose,
                    "status": t.status,
                    "cvat_task_id": t.cvat_task_id,
                    "cvat_project_name": t.cvat_project_name,
                    "prelabel_model_id": t.prelabel_model_id,
                    "prelabel_used_sahi": bool(t.prelabel_used_sahi),
                    "frame_count": t.frame_count,
                    "labeled_frames": t.labeled_frames,
                    "box_count": t.box_count,
                    "precision_prelabel": t.precision_prelabel,
                    "recall_prelabel": t.recall_prelabel,
                    "edit_rate_union": t.edit_rate_union,
                    "fn_added_rate": t.fn_added_rate,
                    "fp_deleted_rate": t.fp_deleted_rate,
                    "iaa_f1_50": t.iaa_f1_50,
                    "iaa_cohen_kappa": t.iaa_cohen_kappa,
                }
                for t in tasks
            ]

    def create_annotation_task_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a Domain 2 `AnnotationTask` bound to a session and clip."""
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            task = repo.create_annotation_task(
                session_id=int(payload["session_id"]),
                clip_id=int(payload["clip_id"]),
                split_purpose=str(payload.get("split_purpose") or "train").strip().lower(),
                dataset_id=(
                    int(payload["dataset_id"])
                    if payload.get("dataset_id") is not None
                    else None
                ),
                cvat_task_id=(
                    int(payload["cvat_task_id"])
                    if payload.get("cvat_task_id") is not None
                    else None
                ),
                cvat_project_name=str(payload.get("cvat_project_name") or "").strip() or None,
            )
            if payload.get("frame_count") is not None:
                task.frame_count = int(payload["frame_count"])
                session.flush()
            return {
                "task_id": int(task.task_id),
                "split_purpose": task.split_purpose,
                "status": task.status,
                "cvat_project_name": task.cvat_project_name,
                "frame_count": task.frame_count,
            }

    def _stage_task_frames_dir(
        self, task_id: int, images: Sequence[str] | None = None
    ) -> Path:
        """Return task-isolated frame directory (staging selected images from `campus6/images`)."""
        task_frames_dir = (
            self.repo_root / "data" / "annotations" / "tasks" / f"task_{task_id}" / "frames"
        )
        src_images_dir = self.repo_root / "data" / "datasets" / "campus6" / "images"
        if images:
            task_frames_dir.mkdir(parents=True, exist_ok=True)
            for name in images:
                clean = Path(str(name)).name
                src_p = src_images_dir / clean
                if src_p.is_file():
                    shutil.copy2(src_p, task_frames_dir / clean)
            return task_frames_dir
        if task_frames_dir.is_dir() and any(task_frames_dir.iterdir()):
            return task_frames_dir
        return src_images_dir

    def _resolve_prelabel_detector(self, payload: dict[str, Any]) -> DetectorProtocol:
        if self._pre_annotator_override is not None:
            return self._pre_annotator_override
        if self._detector_override is not None:
            return self._detector_override
        scale = str(
            payload.get("model_scale")
            or self.lifecycle_config.model_routing.pre_annotation_model
        )
        base_mcfg = load_model_config(self.repo_root / "configs" / "model.yaml")
        from dataclasses import replace

        return YOLODetector(
            replace(base_mcfg, scale=scale, weights_path=f"models/weights/{scale}.pt", half=False),
            repo_root=self.repo_root,
        )

    def prelabel_annotation_task(
        self, task_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Run offline COCO/SAHI pre-labeling into immutable task snapshot (blocked on `test`)."""
        images = payload.get("images")
        selected = [str(x) for x in images] if isinstance(images, list) and images else None
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            if task.split_purpose == "test":
                raise ValueError(
                    "Pre-labeling is strictly forbidden on split_purpose='test' tasks."
                )
            split_purpose = task.split_purpose
            det_row = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "detector")
                .order_by(ModelVersion.model_id.asc())
            )
            pre_model_id = (
                int(payload["prelabel_model_id"])
                if payload.get("prelabel_model_id") is not None
                else (int(det_row.model_id) if det_row is not None else None)
            )

        frames_dir = self._stage_task_frames_dir(task_id, selected)
        snap_rel = f"data/annotations/prelabels/task_{task_id}"
        snap_abs = self.repo_root / snap_rel
        use_sahi = bool(payload.get("use_sahi", False))
        conf_thr = float(payload.get("conf_threshold", 0.25))

        summary = prelabel_task_frames(
            frames_dir=frames_dir,
            snapshot_dir=snap_abs,
            detector=self._resolve_prelabel_detector(payload),
            split_purpose=split_purpose,
            use_sahi=use_sahi,
            conf_threshold=conf_thr,
        )

        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is not None:
                task.prelabel_model_id = pre_model_id
                task.prelabel_used_sahi = use_sahi
                task.prelabel_snapshot_dir = snap_rel
                task.frame_count = int(summary["frames_processed"])
                task.status = "prelabeled"

        return {
            "task_id": int(task_id),
            "status": "prelabeled",
            "snapshot_dir": snap_rel,
            **summary,
        }

    def export_annotation_task_cvat_zip(
        self, task_id: int, *, images: Sequence[str] | None = None
    ) -> Path:
        """Build downloadable Ultralytics YOLO 1.0 ZIP bundle for local CVAT upload."""
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            split_name = task.split_purpose if task.split_purpose in {"train", "val", "test"} else "train"
            snap_rel = task.prelabel_snapshot_dir

        frames_dir = self._stage_task_frames_dir(task_id, images)
        labels_dir = (self.repo_root / snap_rel) if snap_rel else None
        out_rel = f"data/annotations/exports/task_{task_id}_yolo.zip"
        out_abs = self.repo_root / out_rel
        bridge = CvatBridge(repo_root=self.repo_root)
        bridge.export_yolo_bundle(
            frames_dir=frames_dir,
            out_zip_path=out_abs,
            labels_dir=labels_dir,
            split_name=split_name,
        )

        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is not None:
                task.cvat_export_zip_path = out_rel
                if task.status in {"pending_extract", "prelabeled"}:
                    task.status = "in_cvat"
        return out_abs

    def import_annotation_task_cvat_zip(
        self, task_id: int, *, zip_bytes: bytes | None = None, zip_rel_path: str | None = None
    ) -> dict[str, Any]:
        """Validate imported CVAT YOLO ZIP through 4 gates and compute Hungarian QA telemetry."""
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            snap_rel = task.prelabel_snapshot_dir

        if zip_bytes is not None:
            zip_abs = (
                self.repo_root / "data" / "annotations" / "imports" / f"task_{task_id}_import.zip"
            )
            zip_abs.parent.mkdir(parents=True, exist_ok=True)
            zip_abs.write_bytes(zip_bytes)
        elif zip_rel_path:
            zip_abs = self._resolve_repo_rel_path(zip_rel_path)
        else:
            raise ValueError("Provide a CVAT ZIP file upload or relative zip_path.")

        frames_dir = self._stage_task_frames_dir(task_id, None)
        expected_stems = {
            p.stem
            for p in frames_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        }
        human_dir = self.repo_root / "data" / "annotations" / "human" / f"task_{task_id}"
        imp_res = import_cvat_yolo_zip(
            zip_path=zip_abs,
            dest_labels_dir=human_dir,
            expected_stems=expected_stems,
        )

        # Mirror verified clean `.txt` labels into canonical `campus6/labels`
        campus_lbls = self.repo_root / "data" / "datasets" / "campus6" / "labels"
        campus_lbls.mkdir(parents=True, exist_ok=True)
        for txt_p in human_dir.glob("*.txt"):
            shutil.copy2(txt_p, campus_lbls / txt_p.name)

        qa_summary: dict[str, Any] = {
            "box_count": int(imp_res["accepted_boxes"]),
            "empty_negative_frames": int(imp_res["empty_negative_frames"]),
            "precision_prelabel": None,
            "recall_prelabel": None,
            "edit_rate_union": None,
            "fn_added_rate": None,
            "fp_deleted_rate": None,
        }
        if snap_rel and (self.repo_root / snap_rel).is_dir():
            qa = compute_prelabel_qa_metrics(
                prelabel_dir=self.repo_root / snap_rel,
                human_dir=human_dir,
            )
            qa_summary.update(qa)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            repo.update_annotation_task_qa(
                int(task_id),
                status="imported",
                labeled_frames=int(imp_res["accepted_frames"]),
                box_count=int(imp_res["accepted_boxes"]),
                precision_prelabel=qa_summary["precision_prelabel"],
                recall_prelabel=qa_summary["recall_prelabel"],
                edit_rate_union=qa_summary["edit_rate_union"],
                fn_added_rate=qa_summary["fn_added_rate"],
                fp_deleted_rate=qa_summary["fp_deleted_rate"],
            )

        self.vault.invalidate_cache()
        return {
            "task_id": int(task_id),
            "status": "imported",
            "labeled_frames": int(imp_res["accepted_frames"]),
            "empty_negative_frames": int(imp_res["empty_negative_frames"]),
            "quarantined": imp_res["quarantined"],
            "qa_metrics": qa_summary,
        }

    def list_experiments_summary(
        self, *, experiment_code: str | None = None, dataset_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Fetch DB-backed E1-E4 experiment rows for `/experiments` and exports."""
        with session_scope(self.session_factory) as session:
            return summarize_experiment_runs(
                session,
                experiment_code=experiment_code,
                dataset_id=dataset_id,
            )

    def list_model_versions(self) -> list[dict[str, Any]]:
        """List registered `ModelVersion` checkpoints with traceability fields."""
        routing = self.get_model_routing_context()["routing"]
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(ModelVersion).order_by(ModelVersion.model_id.desc())
            ).all()
            return [
                {
                    "model_id": int(m.model_id),
                    "name": m.name,
                    "version": m.version,
                    "kind": m.kind,
                    "framework": m.framework,
                    "status": m.status,
                    "weights_path": m.weights_path,
                    "weights_sha256": m.weights_sha256,
                    "dataset_id": m.dataset_id,
                    "training_job_id": m.training_job_id,
                    "parent_model_id": m.parent_model_id,
                    "gate_certified": bool((m.config or {}).get("gate_certified")),
                    "is_active_live": routing.get("active_live_detector_model_id") == int(m.model_id),
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
                for m in rows
            ]

    def list_pipeline_runs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """List recent `PipelineRun` records for `Pipeline -> Runs`."""
        with session_scope(self.session_factory) as session:
            runs = session.scalars(
                select(PipelineRun).order_by(PipelineRun.run_id.desc()).limit(limit)
            ).all()
            cams = {
                int(c.camera_id): c.name
                for c in session.scalars(select(Camera)).all()
            }
            return [
                {
                    "run_id": int(r.run_id),
                    "camera_id": int(r.camera_id),
                    "camera_name": cams.get(int(r.camera_id), f"cam#{r.camera_id}"),
                    "source_uri": r.source_uri,
                    "status": r.status,
                    "frames_processed": r.frames_processed,
                    "avg_fps": r.avg_fps,
                    "started_at": r.started_at.isoformat() if r.started_at else None,
                    "ended_at": r.ended_at.isoformat() if r.ended_at else None,
                }
                for r in runs
            ]

    def list_users_and_roles(self) -> dict[str, Any]:
        """List non-deleted users with roles, lockout status, and last login timestamps."""
        with session_scope(self.session_factory) as session:
            roles = session.scalars(select(Role).order_by(Role.role_id.asc())).all()
            role_map = {int(r.role_id): r.role_name for r in roles}
            users = session.scalars(
                select(User).where(User.not_deleted()).order_by(User.user_id.asc())
            ).all()
            return {
                "roles": [r.role_name for r in roles],
                "users": [
                    {
                        "user_id": int(u.user_id),
                        "username": u.username,
                        "email": u.email,
                        "role_name": role_map.get(int(u.role_id), "Viewer"),
                        "is_active": bool(u.is_active),
                        "failed_login_attempts": int(u.failed_login_attempts or 0),
                        "locked_until": u.locked_until.isoformat() if u.locked_until else None,
                        "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
                    }
                    for u in users
                ],
            }

    def create_rbac_user(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or update an RBAC user via Admin Tools."""
        from video_analytics.dashboard.auth import ensure_user

        username = str(payload.get("username") or "").strip()
        email = str(payload.get("email") or "").strip()
        password = str(payload.get("password") or "")
        role_name = str(payload.get("role_name") or "Viewer").strip()
        with session_scope(self.session_factory) as session:
            user = ensure_user(
                session,
                username=username,
                email=email,
                password_plaintext=password,
                role_name=role_name,
            )
            return {
                "user_id": int(user.user_id),
                "username": user.username,
                "email": user.email,
                "role_name": role_name,
            }

    def unlock_user_account(self, user_id: int) -> dict[str, Any]:
        """Reset failed login counter & lockout timestamp for `user_id`."""
        with session_scope(self.session_factory) as session:
            user = session.get(User, int(user_id))
            if user is None or user.deleted_at is not None:
                raise ValueError(f"user_id={user_id} not found")
            user.failed_login_attempts = 0
            user.locked_until = None
            return {"user_id": int(user.user_id), "username": user.username, "unlocked": True}

    def get_system_health(self) -> dict[str, Any]:
        """Return GPU/FP32, DB dialect, CVAT config, disk usage, and active worker health."""
        total_b, used_b, free_b = shutil.disk_usage(self.repo_root)
        active_job = next(
            (j for j in self.list_training_jobs(limit=5) if j["status"] == "running"),
            None,
        )
        return {
            "gpu_target": "NVIDIA GeForce GTX 1080 (Pascal GP104)",
            "precision_mode": "FP32 (amp=False, half=False)",
            "db_dialect": self.engine.dialect.name,
            "cvat": {
                "enabled": bool(self.lifecycle_config.annotation_cvat.cvat_url),
                "base_url": self.lifecycle_config.annotation_cvat.cvat_url,
                "use_sahi": bool(self.lifecycle_config.annotation_cvat.sahi_tile_size > 0),
                "test_skip_prelabel": bool(self.lifecycle_config.annotation_cvat.test_skip_prelabel),
            },
            "disk_free_gb": round(free_b / (1024**3), 2),
            "disk_total_gb": round(total_b / (1024**3), 2),
            "stream_running": self.orchestrator.get_snapshot().status == "running",
            "active_training_job": active_job,
        }

    def shutdown(self) -> None:
        """Stop background workers and training subprocesses cleanly on app teardown."""
        self.stop_video_stream()
        proc = self._training_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        t_train = self._training_thread
        if t_train is not None and t_train.is_alive():
            t_train.join(timeout=2.0)
