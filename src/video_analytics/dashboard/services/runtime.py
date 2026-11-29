"""Unified DashboardRuntime facade composing domain service mixins cleanly."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import FramePacket
from video_analytics.common.config import (
    LifecycleConfig,
    load_lifecycle_config,
    load_tracker_config,
)
from video_analytics.dashboard.services.admin_service import AdminOpsServiceMixin
from video_analytics.dashboard.services.cvat_service import CvatAnnotationServiceMixin
from video_analytics.dashboard.services.dataset_service import DatasetVaultServiceMixin
from video_analytics.dashboard.services.evaluation_service import EvaluationServiceMixin
from video_analytics.dashboard.services.monitor_service import MonitorAnalyticsServiceMixin
from video_analytics.dashboard.services.pipeline_service import PipelineServiceMixin
from video_analytics.dashboard.services.routing_service import ModelRoutingServiceMixin
from video_analytics.dashboard.services.session_service import VideoSessionServiceMixin
from video_analytics.dashboard.services.training_observability import (
    TrainingObservabilityMixin,
)
from video_analytics.dashboard.services.training_service import TrainingServiceMixin
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.vault import DataVaultService
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import DetectorProtocol
from video_analytics.pipeline.orchestrator import PipelineOrchestrator
from video_analytics.storage.models import utcnow
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper


class DashboardRuntime(
    PipelineServiceMixin,
    MonitorAnalyticsServiceMixin,
    TrainingObservabilityMixin,
    TrainingServiceMixin,
    ModelRoutingServiceMixin,
    EvaluationServiceMixin,
    VideoSessionServiceMixin,
    DatasetVaultServiceMixin,
    CvatAnnotationServiceMixin,
    AdminOpsServiceMixin,
):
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
        real_scripts = str(Path(__file__).resolve().parents[4] / "scripts")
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
        self._cancelled_job_ids: set[int] = set()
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
