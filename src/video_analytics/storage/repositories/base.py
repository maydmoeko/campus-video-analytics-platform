"""Shared constants and UTC validation helpers for domain repositories (`[REQ-011-02]`)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from video_analytics.storage.models import Camera, ModelVersion, VideoSession
from sqlalchemy import select

DEFAULT_CLASS_ORDER: tuple[tuple[int, str], ...] = (
    (0, "person"),
    (1, "bicycle"),
    (2, "car"),
    (3, "motorcycle"),
    (4, "bus"),
    (5, "truck"),
)

_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "stopped"})
_VALID_SPLIT_PURPOSES = frozenset({"train", "val", "test", "audit"})
_VALID_TASK_STATUSES = frozenset(
    {"pending_extract", "prelabeled", "in_cvat", "imported", "verified", "rejected"}
)
_VALID_TRAINING_SCALES = frozenset({"n", "s", "m"})
_VALID_TRAINING_STATUSES = frozenset(
    {"queued", "running", "completed", "failed", "cancelled"}
)
_VALID_EXPERIMENT_CODES = frozenset({"E1", "E2", "E3", "E4"})
_VALID_EVAL_SPLITS = frozenset({"val", "test", "clip"})
_HARDWARE_SPEC_FIELDS = (
    "gpu",
    "cpu",
    "ram_gb",
    "os",
    "cuda_version",
    "pytorch_version",
    "opencv_version",
)


def _ensure_utc(value: datetime, field_name: str) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC."""
    if value.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC, got naive datetime")
    return value.astimezone(timezone.utc)


class BaseRepository:
    """Base SQLAlchemy 2.0 session-backed repository."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _require_active_camera(self, camera_id: int) -> Camera:
        cam = self.session.scalar(
            select(Camera).where(Camera.camera_id == camera_id, Camera.not_deleted())
        )
        if cam is None:
            raise ValueError(f"camera_id={camera_id} not found or deleted")
        return cam

    def _require_active_session(self, session_id: int) -> VideoSession:
        vs = self.session.scalar(
            select(VideoSession).where(
                VideoSession.session_id == session_id,
                VideoSession.not_deleted(),
            )
        )
        if vs is None:
            raise ValueError(f"session_id={session_id} not found or deleted")
        return vs

    def _require_detector_model(self, model_id: int, field_name: str) -> ModelVersion:
        model = self.session.get(ModelVersion, model_id)
        if model is None or model.kind != "detector":
            raise ValueError(
                f"{field_name}={model_id} must reference a detector ModelVersion"
            )
        return model
