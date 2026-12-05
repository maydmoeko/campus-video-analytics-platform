"""Explicit typed `ServiceContainer` composing Flask dashboard domain services (`[REQ-010-03]`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import FramePacket
from video_analytics.common.config import load_lifecycle_config, load_tracker_config
from video_analytics.common.paths import ProjectPaths
from video_analytics.dashboard.services.admin_service import AdminOpsService
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.cvat_service import CvatAnnotationService
from video_analytics.dashboard.services.dataset_service import DatasetStudioService
from video_analytics.dashboard.services.evaluation_service import EvaluationService
from video_analytics.dashboard.services.monitor_service import MonitorAnalyticsService
from video_analytics.dashboard.services.pipeline_service import PipelineControlService
from video_analytics.dashboard.services.routing_service import ModelRoutingService
from video_analytics.dashboard.services.session_service import VideoSessionService
from video_analytics.dashboard.services.training_observability import (
    TrainingObservabilityService,
)
from video_analytics.dashboard.services.training_service import TrainingService
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.vault import DataVaultService
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import DetectorProtocol
from video_analytics.pipeline.orchestrator import PipelineOrchestrator
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    ensure_sqlite_schema_and_views,
    session_scope,
    verify_alembic_schema_current,
)
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper


def _resolve_or_seed_default_entities(
    engine: Engine,
    session_factory: sessionmaker[Session],
    repo_root: Path,
) -> tuple[int, int, int | None]:
    """Ensure baseline schema/seed entities exist without mutating `sys.path`."""
    verify_alembic_schema_current(engine)

    # Auto-create tables + views on fresh SQLite dev/test files if not yet initialized
    if engine.dialect.name == "sqlite":
        ensure_sqlite_schema_and_views(engine)

    with session_scope(session_factory) as session:
        repo = AnalyticsRepository(session)
        cams = repo.list_active_cameras(status=None)
        det = repo.get_latest_model_by_kind("detector")
        if not cams or det is None:
            seeded = seed_seminar2_defaults(
                session,
                model_config_path=repo_root / "configs" / "model.yaml",
                tracking_config_path=repo_root / "configs" / "tracking.yaml",
                counting_lines_config_path=repo_root / "configs" / "counting_lines.yaml",
                repo_root=repo_root,
            )
            return (
                seeded.camera_id,
                seeded.detector_model_id,
                seeded.tracker_model_id,
            )

        trk = repo.get_latest_model_by_kind("tracker")
        return (
            int(cams[0].camera_id),
            int(det.model_id),
            int(trk.model_id) if trk is not None else None,
        )


class ServiceContainer:
    """Dependency-injected container owning typed domain services (replaces 10-mixin God class)."""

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
        owns_engine: bool = False,
    ) -> None:
        self._owns_engine = bool(owns_engine)
        paths = ProjectPaths(repo_root)
        lifecycle_cfg = load_lifecycle_config(paths.lifecycle_yaml)
        annotator = AnnotationStudioService(
            repo_root=repo_root,
            pre_annotator_override=pre_annotator_override,
            capture_source_factory=capture_source_factory,
            paths=paths,
        )
        vault = DataVaultService(repo_root=repo_root, paths=paths)

        cam_id, det_id, trk_id = _resolve_or_seed_default_entities(
            engine, session_factory, repo_root
        )
        if lifecycle_cfg.model_routing.active_live_detector_model_id is not None:
            det_id = lifecycle_cfg.model_routing.active_live_detector_model_id

        trk_yaml = repo_root / "configs" / "tracking.yaml"
        base_trk_cfg = load_tracker_config(trk_yaml) if trk_yaml.is_file() else None
        fps_tracker = ByteTrackerWrapper.from_camera_fps(
            base_trk_cfg,
            native_fps=lifecycle_cfg.fps_profile.native_fps,
            lost_hold_seconds=lifecycle_cfg.fps_profile.lost_hold_seconds,
        )
        photometric = PhotometricPreconditioner.from_config(lifecycle_cfg.photometric)

        orchestrator = PipelineOrchestrator(
            session_factory=session_factory,
            camera_id=cam_id,
            detector_model_id=det_id,
            tracker_model_id=trk_id,
            detector=detector_override,
            tracker=fps_tracker,
            photometric=photometric,
            roi_polygon_norm=lifecycle_cfg.photometric.roi_polygon_normalized,
            min_box_area_px=lifecycle_cfg.photometric.min_box_area_px,
            max_aspect_ratio=lifecycle_cfg.photometric.max_aspect_ratio,
            min_track_frames=lifecycle_cfg.fps_profile.min_track_frames,
            encode_jpeg=True,
            repo_root=repo_root,
        )

        self.ctx = ServiceContext(
            engine=engine,
            session_factory=session_factory,
            database_url=database_url,
            repo_root=repo_root,
            lifecycle_config=lifecycle_cfg,
            annotator=annotator,
            vault=vault,
            orchestrator=orchestrator,
            allow_loopback_http=bool(allow_loopback_http),
            max_upload_bytes=int(max_upload_bytes),
            detector_override=detector_override,
            pre_annotator_override=pre_annotator_override,
            capture_source_factory=capture_source_factory,
        )

        # Explicit DAG composition of typed domain services
        self.routing = ModelRoutingService(self.ctx)
        self.sessions = VideoSessionService(self.ctx)
        self.datasets = DatasetStudioService(self.ctx, self.routing)
        self.cvat = CvatAnnotationService(self.ctx)
        self.monitor = MonitorAnalyticsService(self.ctx)
        self.observability = TrainingObservabilityService(self.ctx)
        self.training = TrainingService(self.ctx, self.observability)
        self.pipeline = PipelineControlService(self.ctx, self.training)
        self.evaluation = EvaluationService(self.ctx, self.routing, self.sessions)
        self.admin = AdminOpsService(self.ctx, self.training)

        self.training.recover_orphaned_training_jobs()

    @property
    def engine(self) -> Engine:
        return self.ctx.engine

    @property
    def session_factory(self) -> sessionmaker[Session]:
        return self.ctx.session_factory

    @property
    def repo_root(self) -> Path:
        return self.ctx.repo_root

    @property
    def lifecycle_config(self):
        return self.ctx.lifecycle_config

    @property
    def annotator(self) -> AnnotationStudioService:
        return self.ctx.annotator

    @property
    def vault(self) -> DataVaultService:
        return self.ctx.vault

    @property
    def orchestrator(self) -> PipelineOrchestrator:
        return self.ctx.orchestrator

    def shutdown(self) -> None:
        """Stop background stream and training workers cleanly and dispose owned engine."""
        self.pipeline.stop_video_stream()
        self.training.shutdown()
        if self._owns_engine:
            self.ctx.engine.dispose()
