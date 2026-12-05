"""Domain 1 ORM models: Core Operational Schema (`edge_devices`..`detection_events`) (`[REQ-011-01]`)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    REAL,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from video_analytics.storage.models.base import (
    Base,
    BigIntPK,
    CreatedMixin,
    InetType,
    JSONType,
    SoftDeleteMixin,
    TimestampMixin,
    UTCDateTime,
    _URL_CREDENTIALS,
    _require_relative_or_none,
)


class EdgeDevice(Base, TimestampMixin, SoftDeleteMixin):
    """Edge stream relay device (e.g. Raspberry Pi 3 Model B+)."""

    __tablename__ = "edge_devices"

    edge_device_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    device_type: Mapped[str] = mapped_column(Text, nullable=False)
    ip_address: Mapped[str] = mapped_column(InetType, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'active'")
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance')",
            name="ck_edge_devices_status",
        ),
        Index(
            "ux_edge_devices_ip",
            "ip_address",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
    )


class ObjectClass(Base, TimestampMixin):
    """Fixed COCO-aligned class order (0..5), seeded by migration 0001."""

    __tablename__ = "object_classes"

    class_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    class_name: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("class_name", name="uq_object_classes_class_name"),
    )


class Camera(Base, TimestampMixin, SoftDeleteMixin):
    """A video source: a recorded file (virtual camera) or an RTSP stream."""

    __tablename__ = "cameras"

    camera_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    edge_device_id: Mapped[int | None] = mapped_column(
        ForeignKey("edge_devices.edge_device_id", name="fk_cameras_edge_device_id")
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str | None] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    rtsp_url: Mapped[str | None] = mapped_column(Text)
    resolution_width: Mapped[int | None] = mapped_column(Integer)
    resolution_height: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'active'")
    )
    installed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    edge_device: Mapped[EdgeDevice | None] = relationship()
    counting_lines: Mapped[list[CountingLine]] = relationship(back_populates="camera")

    __table_args__ = (
        CheckConstraint("source_type IN ('rtsp', 'file')", name="ck_cameras_source_type"),
        CheckConstraint(
            "source_type <> 'rtsp' OR rtsp_url IS NOT NULL",
            name="ck_cameras_rtsp_url_required",
        ),
        CheckConstraint(
            "rtsp_url IS NULL OR rtsp_url NOT LIKE '%://%@%'",
            name="ck_cameras_rtsp_url_no_credentials",
        ),
        CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance')", name="ck_cameras_status"
        ),
        CheckConstraint(
            "resolution_width IS NULL OR resolution_width > 0",
            name="ck_cameras_resolution_width_positive",
        ),
        CheckConstraint(
            "resolution_height IS NULL OR resolution_height > 0",
            name="ck_cameras_resolution_height_positive",
        ),
        Index(
            "ux_cameras_name",
            "name",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
        Index("ix_cameras_edge_device_id", "edge_device_id"),
    )

    @validates("rtsp_url")
    def _reject_embedded_credentials(self, _key: str, value: str | None) -> str | None:
        if value and _URL_CREDENTIALS.match(value):
            raise ValueError(
                "rtsp_url must not contain credentials; keep them in .env"
            )
        return value


class ModelVersion(Base, TimestampMixin):
    """A detector (yolov8n/s/m) or tracker (bytetrack) configuration."""

    __tablename__ = "model_versions"

    model_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    framework: Mapped[str | None] = mapped_column(Text)
    weights_path: Mapped[str | None] = mapped_column(Text)
    config: Mapped[dict | None] = mapped_column(JSONType)
    training_job_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "training_jobs.job_id",
            name="fk_model_versions_training_job_id",
            use_alter=True,
        )
    )
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "datasets.dataset_id",
            name="fk_model_versions_dataset_id",
            use_alter=True,
        )
    )
    parent_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.model_id", name="fk_model_versions_parent_model_id")
    )
    weights_sha256: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default="pretrained", server_default=text("'pretrained'")
    )

    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_model_versions_name_version"),
        CheckConstraint("kind IN ('detector', 'tracker')", name="ck_model_versions_kind"),
        CheckConstraint(
            "status IN ('pretrained', 'candidate', 'certified', 'active_live')",
            name="ck_model_versions_status",
        ),
        CheckConstraint(
            "weights_path IS NULL OR "
            "(weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%')",
            name="ck_model_versions_weights_path_relative",
        ),
        Index("ix_model_versions_training_job_id", "training_job_id"),
        Index("ix_model_versions_dataset_id", "dataset_id"),
        Index("ix_model_versions_parent_model_id", "parent_model_id"),
    )

    @validates("weights_path")
    def _relative_weights(self, _key: str, value: str | None) -> str | None:
        return _require_relative_or_none(value, "weights_path")


class CountingLine(Base, TimestampMixin):
    """Virtual counting line. Active while deactivated_at IS NULL."""

    __tablename__ = "counting_lines"

    line_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.camera_id"), nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    coordinates: Mapped[list] = mapped_column(JSONType, nullable=False)
    frame_width: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_height: Mapped[int] = mapped_column(Integer, nullable=False)
    in_direction: Mapped[str] = mapped_column(Text, nullable=False)
    deactivated_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    camera: Mapped[Camera] = relationship(back_populates="counting_lines")

    __table_args__ = (
        CheckConstraint(
            "in_direction IN ('positive', 'negative')",
            name="ck_counting_lines_in_direction",
        ),
        CheckConstraint("frame_width > 0", name="ck_counting_lines_frame_width_positive"),
        CheckConstraint("frame_height > 0", name="ck_counting_lines_frame_height_positive"),
        Index("ix_counting_lines_camera_id", "camera_id"),
    )

    @property
    def is_active(self) -> bool:
        return self.deactivated_at is None


class PipelineRun(Base, TimestampMixin):
    """One execution of detector + tracker over one source."""

    __tablename__ = "pipeline_runs"

    run_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.camera_id"), nullable=False)
    detector_model_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.model_id"), nullable=False
    )
    tracker_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.model_id")
    )
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_sessions.session_id", name="fk_pipeline_runs_session_id")
    )
    clip_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_clips.clip_id", name="fk_pipeline_runs_clip_id")
    )
    recorded_start_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    params: Mapped[dict | None] = mapped_column(JSONType)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'running'")
    )
    started_at: Mapped[datetime] = mapped_column(
        UTCDateTime, server_default=func.now(), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    camera: Mapped[Camera] = relationship()
    detector_model: Mapped[ModelVersion] = relationship(foreign_keys=[detector_model_id])
    tracker_model: Mapped[ModelVersion | None] = relationship(
        foreign_keys=[tracker_model_id]
    )
    tracks: Mapped[list[Track]] = relationship(back_populates="pipeline_run")

    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'stopped')",
            name="ck_pipeline_runs_status",
        ),
        CheckConstraint(
            "source_uri NOT LIKE '/%' AND source_uri NOT LIKE '%:%'",
            name="ck_pipeline_runs_source_uri_relative",
        ),
        Index("ix_pipeline_runs_camera_id", "camera_id"),
        Index("ix_pipeline_runs_cam_started", "camera_id", "started_at"),
        Index("ix_pipeline_runs_detector_model_id", "detector_model_id"),
        Index("ix_pipeline_runs_tracker_model_id", "tracker_model_id"),
        Index("ix_pipeline_runs_session_id", "session_id"),
        Index("ix_pipeline_runs_clip_id", "clip_id"),
    )


class Track(Base, TimestampMixin):
    """One tracked object within one run."""

    __tablename__ = "tracks"

    track_id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(
        ForeignKey("pipeline_runs.run_id"), nullable=False
    )
    tracker_track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_id: Mapped[int] = mapped_column(
        ForeignKey("object_classes.class_id"), nullable=False
    )
    first_seen_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    last_seen_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    first_frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    last_frame_index: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'active'")
    )

    pipeline_run: Mapped[PipelineRun] = relationship(back_populates="tracks")
    object_class: Mapped[ObjectClass] = relationship()
    events: Mapped[list[DetectionEvent]] = relationship(back_populates="track")

    __table_args__ = (
        UniqueConstraint(
            "pipeline_run_id", "tracker_track_id", name="uq_tracks_run_tracker"
        ),
        CheckConstraint("status IN ('active', 'closed')", name="ck_tracks_status"),
        Index("ix_tracks_class_id", "class_id"),
    )


class DetectionEvent(Base, CreatedMixin):
    """Append-only line-crossing event."""

    __tablename__ = "detection_events"

    event_id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    track_id: Mapped[int] = mapped_column(
        ForeignKey("tracks.track_id"), nullable=False
    )
    line_id: Mapped[int] = mapped_column(
        ForeignKey("counting_lines.line_id"), nullable=False
    )
    direction: Mapped[str] = mapped_column(Text, nullable=False)
    event_timestamp: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    video_time_s: Mapped[float] = mapped_column(REAL, nullable=False)
    frame_ref: Mapped[str | None] = mapped_column(Text)
    confidence_score: Mapped[float | None] = mapped_column(REAL)

    track: Mapped[Track] = relationship(back_populates="events")
    line: Mapped[CountingLine] = relationship()

    __table_args__ = (
        UniqueConstraint("track_id", "line_id", name="uq_detection_events_track_line"),
        CheckConstraint("direction IN ('IN', 'OUT')", name="ck_detection_events_direction"),
        CheckConstraint(
            "confidence_score IS NULL OR confidence_score BETWEEN 0 AND 1",
            name="ck_detection_events_confidence_range",
        ),
        CheckConstraint(
            "frame_ref IS NULL OR "
            "(frame_ref NOT LIKE '/%' AND frame_ref NOT LIKE '%:%')",
            name="ck_detection_events_frame_ref_relative",
        ),
        Index("ix_detection_events_line_time", "line_id", "event_timestamp"),
        Index("ix_detection_events_timestamp", "event_timestamp"),
    )


__all__ = [
    "Camera",
    "CountingLine",
    "DetectionEvent",
    "EdgeDevice",
    "ModelVersion",
    "ObjectClass",
    "PipelineRun",
    "Track",
]
