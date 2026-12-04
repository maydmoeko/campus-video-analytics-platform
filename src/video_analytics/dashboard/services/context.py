"""Shared typed execution context for composed Flask dashboard domain services."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading

from flask import g, has_request_context
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import FramePacket
from video_analytics.common.config import ConfigValidationError, LifecycleConfig
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.vault import DataVaultService
from video_analytics.detection.yolo_detector import DetectorProtocol
from video_analytics.pipeline.orchestrator import PipelineOrchestrator
from video_analytics.storage.session import session_scope


@dataclass
class ServiceContext:
    """Explicit dependency bundle injected into single-responsibility domain services."""

    engine: Engine
    session_factory: sessionmaker[Session]
    database_url: str
    repo_root: Path
    lifecycle_config: LifecycleConfig
    annotator: AnnotationStudioService
    vault: DataVaultService
    orchestrator: PipelineOrchestrator
    allow_loopback_http: bool = False
    max_upload_bytes: int = 512 * 1024 * 1024
    detector_override: DetectorProtocol | None = None
    pre_annotator_override: DetectorProtocol | None = None
    capture_source_factory: Callable[[str], Iterable[FramePacket]] | None = None
    training_lock: threading.Lock = field(default_factory=threading.Lock)
    state_lock: threading.Lock = field(default_factory=threading.Lock)

    @contextmanager
    def db_scope(self) -> Iterator[Session]:
        """Yield Flask request-scoped `g.db_session` when on an HTTP thread, else an isolated worker session."""
        if has_request_context():
            req_sess: Session | None = getattr(g, "db_session", None)
            if req_sess is None:
                req_sess = self.session_factory()
                g.db_session = req_sess
            try:
                yield req_sess
                req_sess.commit()
            except Exception:
                req_sess.rollback()
                raise
            return

        with session_scope(self.session_factory) as worker_sess:
            yield worker_sess

    def resolve_repo_rel_path(self, rel_path: str) -> Path:
        """Resolve `rel_path` as a strict relative path inside `repo_root`."""
        raw = str(rel_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw or ".." in Path(raw).parts:
            raise ConfigValidationError(f"Unsafe or non-relative path: {rel_path!r}")
        resolved = (self.repo_root / raw).resolve()
        try:
            resolved.relative_to(self.repo_root.resolve())
        except ValueError as exc:
            raise ConfigValidationError(
                f"Path escapes repository root: {rel_path!r}"
            ) from exc
        return resolved
