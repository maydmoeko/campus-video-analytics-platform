"""Backward-compatible `DashboardRuntime` facade delegating to composed `ServiceContainer` (`[REQ-010-03]`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import FramePacket
from video_analytics.dashboard.services.container import ServiceContainer
from video_analytics.detection.yolo_detector import DetectorProtocol

_SERVICE_ATTR_ORDER = (
    "pipeline",
    "monitor",
    "training",
    "routing",
    "evaluation",
    "sessions",
    "datasets",
    "cvat",
    "admin",
)


class DashboardRuntime:
    """Thin compatibility facade wrapping `ServiceContainer` (zero 10-way mixin MRO)."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        session_factory: sessionmaker[Session] | None = None,
        database_url: str = "",
        repo_root: Path | None = None,
        detector_override: DetectorProtocol | None = None,
        pre_annotator_override: DetectorProtocol | None = None,
        capture_source_factory: Callable[[str], Iterable[FramePacket]] | None = None,
        allow_loopback_http: bool = False,
        max_upload_bytes: int = 512 * 1024 * 1024,
        container: ServiceContainer | None = None,
    ) -> None:
        if container is not None:
            self.container = container
        else:
            if engine is None or session_factory is None or repo_root is None:
                raise ValueError(
                    "Provide either `container` or `(engine, session_factory, repo_root)`."
                )
            self.container = ServiceContainer(
                engine=engine,
                session_factory=session_factory,
                database_url=database_url,
                repo_root=repo_root,
                detector_override=detector_override,
                pre_annotator_override=pre_annotator_override,
                capture_source_factory=capture_source_factory,
                allow_loopback_http=allow_loopback_http,
                max_upload_bytes=max_upload_bytes,
                owns_engine=False,
            )

    @property
    def engine(self) -> Engine:
        return self.container.ctx.engine

    @property
    def session_factory(self) -> sessionmaker[Session]:
        return self.container.ctx.session_factory

    @property
    def database_url(self) -> str:
        return self.container.ctx.database_url

    @property
    def repo_root(self) -> Path:
        return self.container.ctx.repo_root

    @property
    def allow_loopback_http(self) -> bool:
        return self.container.ctx.allow_loopback_http

    @property
    def max_upload_bytes(self) -> int:
        return self.container.ctx.max_upload_bytes

    @property
    def lifecycle_config(self):
        return self.container.ctx.lifecycle_config

    @property
    def annotator(self):
        return self.container.ctx.annotator

    @property
    def vault(self):
        return self.container.ctx.vault

    @property
    def orchestrator(self):
        return self.container.ctx.orchestrator

    @property
    def training_lock(self):
        return self.container.ctx.training_lock

    @property
    def _state_lock(self):
        return self.container.ctx.state_lock

    @property
    def _detector_override(self) -> DetectorProtocol | None:
        return self.container.ctx.detector_override

    @_detector_override.setter
    def _detector_override(self, value: DetectorProtocol | None) -> None:
        self.container.ctx.detector_override = value

    @property
    def _pre_annotator_override(self) -> DetectorProtocol | None:
        return self.container.ctx.pre_annotator_override

    @_pre_annotator_override.setter
    def _pre_annotator_override(self, value: DetectorProtocol | None) -> None:
        self.container.ctx.pre_annotator_override = value

    @property
    def _capture_source_factory(self):
        return self.container.ctx.capture_source_factory

    @_capture_source_factory.setter
    def _capture_source_factory(self, value: Any) -> None:
        self.container.ctx.capture_source_factory = value

    @property
    def _training_thread(self):
        return self.container.training._training_thread

    @_training_thread.setter
    def _training_thread(self, value: Any) -> None:
        self.container.training._training_thread = value

    @property
    def _training_proc(self):
        return self.container.training._training_proc

    @_training_proc.setter
    def _training_proc(self, value: Any) -> None:
        self.container.training._training_proc = value

    @property
    def _training_state(self) -> dict[str, Any]:
        return self.container.training._training_state

    @_training_state.setter
    def _training_state(self, value: dict[str, Any]) -> None:
        self.container.training._training_state = value

    @property
    def _cancelled_job_ids(self) -> set[int]:
        return self.container.training._cancelled_job_ids

    @property
    def _stream_thread(self):
        return self.container.pipeline._stream_thread

    def shutdown(self) -> None:
        """Delegate shutdown to `ServiceContainer`."""
        self.container.shutdown()

    def __getattr__(self, name: str) -> Any:
        for svc_name in _SERVICE_ATTR_ORDER:
            svc = getattr(self.container, svc_name)
            if hasattr(svc, name):
                return getattr(svc, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
