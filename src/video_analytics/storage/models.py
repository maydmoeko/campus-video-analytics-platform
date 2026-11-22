"""SQLAlchemy 2.0 ORM models -- complete 4-domain 21-table platform schema.

Domains & Tables:
  * Domain 0 (RBAC): roles, users
  * Domain 1 (Core Operational): edge_devices, cameras, object_classes,
      model_versions, counting_lines, pipeline_runs, tracks, detection_events
  * Domain 2 (Sessions, Clips, Annotation & Datasets): video_sessions,
      video_clips, datasets, annotators, annotation_tasks, dataset_splits
  * Domain 3 (Training, Evaluation & Benchmarks): training_jobs,
      hardware_configs, evaluation_runs, evaluation_metrics_by_class,
      count_validations (+ view v_count_validations)

Design notes
  * PostgreSQL is the primary database; the same models create_all() cleanly on
    SQLite for unit tests (JSONB/INET/BIGSERIAL use dialect variants below).
  * Every timestamp is timezone-aware UTC. UTCDateTime refuses naive datetimes
    and re-attaches UTC when SQLite hands back naive values.
  * 3-tier audit timestamp & soft-delete policy:
      TimestampMixin + SoftDeleteMixin -> users, edge_devices, cameras,
                                          video_sessions, datasets, annotators
      TimestampMixin                   -> roles, object_classes, model_versions,
                                          counting_lines, pipeline_runs, tracks
      CreatedMixin (append-only)       -> detection_events, dataset_splits,
                                          hardware_configs, evaluation_runs,
                                          evaluation_metrics_by_class, count_validations
  * In PostgreSQL modified_at is also maintained by trigger set_modified_at().
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from sqlalchemy import (
    REAL,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import INET, JSONB
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    validates,
)
from sqlalchemy.types import JSON

# --------------------------------------------------------------------------
# Portable column types
# --------------------------------------------------------------------------
JSONType = JSON().with_variant(JSONB(), "postgresql")
InetType = String(45).with_variant(INET(), "postgresql")
# SQLite only auto-increments a column declared exactly INTEGER PRIMARY KEY.
BigIntPK = BigInteger().with_variant(Integer(), "sqlite")

COUNT_VALIDATIONS_VIEW_SQL = """
CREATE VIEW v_count_validations AS
SELECT
    validation_id,
    run_id,
    class_id,
    direction,
    manual_ground_truth_count,
    system_output_count,
    created_at,
    CASE
        WHEN manual_ground_truth_count <= 0 THEN NULL
        WHEN (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0 < 0.0 THEN 0.0
        ELSE (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0
    END AS accuracy_pct
FROM count_validations
""".strip()


class UTCDateTime(TypeDecorator):
    """TIMESTAMPTZ that always reads/writes timezone-aware UTC datetimes."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime not allowed; use timezone-aware UTC")
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:  # SQLite returns naive values
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Base and mixins
# --------------------------------------------------------------------------
class Base(DeclarativeBase):
    pass


class CreatedMixin:
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, server_default=func.now(), nullable=False
    )


class TimestampMixin(CreatedMixin):
    modified_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class SoftDeleteMixin:
    deleted_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None

    def soft_delete(self) -> None:
        self.deleted_at = utcnow()

    def restore(self) -> None:
        self.deleted_at = None

    @classmethod
    def not_deleted(cls):
        """Filter clause: select(Camera).where(Camera.not_deleted())."""
        return cls.deleted_at.is_(None)


_URL_CREDENTIALS = re.compile(r"^\w+://[^/@]*@")


def _is_relative_path(value: str) -> bool:
    return not value.startswith("/") and ":" not in value


def _require_relative_or_none(value: str | None, field_name: str) -> str | None:
    if value is not None and not _is_relative_path(value):
        raise ValueError(f"{field_name} must be a relative path, got {value!r}")
    return value


# --------------------------------------------------------------------------
# Domain 0: Authentication & Authorization (RBAC)
# --------------------------------------------------------------------------
class Role(Base, TimestampMixin):
    """RBAC role ('Admin' | 'Operator' | 'Viewer')."""

    __tablename__ = "roles"

    role_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    role_name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    users: Mapped[list[User]] = relationship(back_populates="role")

    __table_args__ = (
        UniqueConstraint("role_name", name="uq_roles_role_name"),
        CheckConstraint(
            "role_name IN ('Admin', 'Operator', 'Viewer')",
            name="ck_roles_role_name",
        ),
    )


class User(Base, TimestampMixin, SoftDeleteMixin):
    """Platform dashboard user account with soft-delete & login toggle."""

    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.role_id"), nullable=False)
    username: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    last_login_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    failed_login_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    locked_until: Mapped[datetime | None] = mapped_column(UTCDateTime)

    role: Mapped[Role] = relationship(back_populates="users")

    __table_args__ = (
        Index(
            "ux_users_username",
            func.lower(username),
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
        Index(
            "ux_users_email",
            func.lower(email),
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
        Index("ix_users_role_id", "role_id"),
    )


# --------------------------------------------------------------------------
# Domain 1: Core Operational Schema
# --------------------------------------------------------------------------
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
    rtsp_url: Mapped[str | None] = mapped_column(Text)  # never with user:pass@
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
    weights_path: Mapped[str | None] = mapped_column(Text)  # relative path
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
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)  # relative path or 'rtsp'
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
    frame_ref: Mapped[str | None] = mapped_column(Text)  # relative snapshot path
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


# --------------------------------------------------------------------------
# Domain 2: Video Sessions & Curated Datasets
# --------------------------------------------------------------------------
class VideoSession(Base, TimestampMixin, SoftDeleteMixin):
    """A contiguous campus video recording session (e.g. 2022-05-17_pm)."""

    __tablename__ = "video_sessions"

    session_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.camera_id"))
    session_code: Mapped[str] = mapped_column(Text, nullable=False)
    source_dir: Mapped[str] = mapped_column(Text, nullable=False)
    start_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    end_time: Mapped[datetime | None] = mapped_column(UTCDateTime)
    fps: Mapped[float | None] = mapped_column(REAL)
    resolution_width: Mapped[int | None] = mapped_column(Integer)
    resolution_height: Mapped[int | None] = mapped_column(Integer)
    weather_conditions: Mapped[str | None] = mapped_column(Text)
    time_block: Mapped[str | None] = mapped_column(Text)
    condition_tag: Mapped[str | None] = mapped_column(Text)
    video_codec: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    camera: Mapped[Camera | None] = relationship()
    clips: Mapped[list[VideoClip]] = relationship(back_populates="session")

    __table_args__ = (
        CheckConstraint(
            "source_dir NOT LIKE '/%' AND source_dir NOT LIKE '%:%'",
            name="ck_video_sessions_source_dir_relative",
        ),
        Index(
            "ux_video_sessions_code",
            "session_code",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
        Index("ix_video_sessions_camera_id", "camera_id"),
    )

    @validates("source_dir")
    def _relative_source_dir(self, _key: str, value: str) -> str:
        if not _is_relative_path(value):
            raise ValueError("source_dir must be a relative path")
        return value


class VideoClip(Base, TimestampMixin):
    """Immutable metadata for a recorded clip belonging to a VideoSession."""

    __tablename__ = "video_clips"

    clip_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey(
            "video_sessions.session_id",
            name="fk_video_clips_session_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    fps: Mapped[float] = mapped_column(REAL, nullable=False)
    duration_s: Mapped[float] = mapped_column(REAL, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)

    session: Mapped[VideoSession] = relationship(back_populates="clips")

    __table_args__ = (
        UniqueConstraint("file_path", name="uq_video_clips_file_path"),
        CheckConstraint(
            "file_path NOT LIKE '/%' AND file_path NOT LIKE '%:%'",
            name="ck_video_clips_file_path_relative",
        ),
        CheckConstraint("fps > 0", name="ck_video_clips_fps_positive"),
        CheckConstraint("duration_s >= 0", name="ck_video_clips_duration_non_negative"),
        CheckConstraint(
            "width > 0 AND height > 0", name="ck_video_clips_resolution_positive"
        ),
        CheckConstraint(
            "frame_count >= 0", name="ck_video_clips_frame_count_non_negative"
        ),
        Index("ix_video_clips_session_id", "session_id"),
    )

    @validates("file_path")
    def _relative_file_path(self, _key: str, value: str) -> str:
        checked = _require_relative_or_none(value, "file_path")
        assert checked is not None
        return checked


class Dataset(Base, TimestampMixin, SoftDeleteMixin):
    """Curated ML dataset version (e.g. campus6 v1.0)."""

    __tablename__ = "datasets"

    dataset_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.user_id"))
    name: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    data_yaml_path: Mapped[str] = mapped_column(Text, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default="draft", server_default=text("'draft'")
    )
    parent_dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.dataset_id", name="fk_datasets_parent_dataset_id")
    )
    manifest_sha256: Mapped[str | None] = mapped_column(String(64))
    split_seed: Mapped[int | None] = mapped_column(Integer)
    frozen_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    creator: Mapped[User | None] = relationship()
    splits: Mapped[list[DatasetSplit]] = relationship(back_populates="dataset")

    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'frozen', 'archived')",
            name="ck_datasets_status",
        ),
        CheckConstraint(
            "data_yaml_path NOT LIKE '/%' AND data_yaml_path NOT LIKE '%:%'",
            name="ck_datasets_yaml_relative",
        ),
        Index(
            "ux_datasets_name_version",
            "name",
            "version",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
    )

    @validates("data_yaml_path")
    def _relative_yaml_path(self, _key: str, value: str) -> str:
        if not _is_relative_path(value):
            raise ValueError("data_yaml_path must be a relative path")
        return value


class Annotator(Base, TimestampMixin, SoftDeleteMixin):
    """Dataset label annotator metadata."""

    __tablename__ = "annotators"

    annotator_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        Index(
            "ux_annotators_name",
            func.lower(name),
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
    )


class AnnotationTask(Base, TimestampMixin):
    """CVAT annotation unit linked to a session, clip, optional prelabel model, and QA stats."""

    __tablename__ = "annotation_tasks"

    task_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("video_sessions.session_id", name="fk_annotation_tasks_session_id"),
        nullable=False,
    )
    clip_id: Mapped[int] = mapped_column(
        ForeignKey("video_clips.clip_id", name="fk_annotation_tasks_clip_id"),
        nullable=False,
    )
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.dataset_id", name="fk_annotation_tasks_dataset_id")
    )
    split_purpose: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="pending_extract",
        server_default=text("'pending_extract'"),
    )
    cvat_task_id: Mapped[int | None] = mapped_column(Integer)
    cvat_project_name: Mapped[str | None] = mapped_column(Text)
    prelabel_model_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "model_versions.model_id", name="fk_annotation_tasks_prelabel_model_id"
        )
    )
    prelabel_used_sahi: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    prelabel_snapshot_dir: Mapped[str | None] = mapped_column(Text)
    cvat_export_zip_path: Mapped[str | None] = mapped_column(Text)
    frame_count: Mapped[int | None] = mapped_column(Integer)
    labeled_frames: Mapped[int | None] = mapped_column(Integer)
    box_count: Mapped[int | None] = mapped_column(Integer)
    precision_prelabel: Mapped[float | None] = mapped_column(REAL)
    recall_prelabel: Mapped[float | None] = mapped_column(REAL)
    edit_rate_union: Mapped[float | None] = mapped_column(REAL)
    fn_added_rate: Mapped[float | None] = mapped_column(REAL)
    fp_deleted_rate: Mapped[float | None] = mapped_column(REAL)
    iaa_f1_50: Mapped[float | None] = mapped_column(REAL)
    iaa_cohen_kappa: Mapped[float | None] = mapped_column(REAL)

    session: Mapped[VideoSession] = relationship()
    clip: Mapped[VideoClip] = relationship()
    dataset: Mapped[Dataset | None] = relationship()
    prelabel_model: Mapped[ModelVersion | None] = relationship()

    __table_args__ = (
        CheckConstraint(
            "split_purpose IN ('train', 'val', 'test', 'audit')",
            name="ck_annotation_tasks_split_purpose",
        ),
        CheckConstraint(
            "status IN ('pending_extract', 'prelabeled', 'in_cvat', 'imported', 'verified', 'rejected')",
            name="ck_annotation_tasks_status",
        ),
        CheckConstraint(
            "split_purpose != 'test' OR (prelabel_model_id IS NULL AND prelabel_used_sahi = false)",
            name="ck_annotation_tasks_test_no_prelabel",
        ),
        CheckConstraint(
            "prelabel_snapshot_dir IS NULL OR "
            "(prelabel_snapshot_dir NOT LIKE '/%' AND prelabel_snapshot_dir NOT LIKE '%:%')",
            name="ck_annotation_tasks_snapshot_relative",
        ),
        CheckConstraint(
            "cvat_export_zip_path IS NULL OR "
            "(cvat_export_zip_path NOT LIKE '/%' AND cvat_export_zip_path NOT LIKE '%:%')",
            name="ck_annotation_tasks_zip_relative",
        ),
        Index("ix_annotation_tasks_session_split", "session_id", "split_purpose"),
        Index("ix_annotation_tasks_clip_id", "clip_id"),
    )

    @validates("prelabel_snapshot_dir", "cvat_export_zip_path")
    def _relative_paths(self, key: str, value: str | None) -> str | None:
        return _require_relative_or_none(value, key)


class DatasetSplit(Base, CreatedMixin):
    """Append-only train/val/test split manifest linked to recording sessions."""

    __tablename__ = "dataset_splits"

    split_id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.dataset_id"), nullable=False
    )
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_sessions.session_id")
    )
    clip_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_clips.clip_id", name="fk_dataset_splits_clip_id")
    )
    annotation_task_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "annotation_tasks.task_id",
            name="fk_dataset_splits_annotation_task_id",
        )
    )
    split_type: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    label_path: Mapped[str] = mapped_column(Text, nullable=False)
    condition_tag: Mapped[str | None] = mapped_column(Text)
    label_sha256: Mapped[str | None] = mapped_column(String(64))

    dataset: Mapped[Dataset] = relationship(back_populates="splits")
    session: Mapped[VideoSession | None] = relationship()
    clip: Mapped[VideoClip | None] = relationship()
    annotation_task: Mapped[AnnotationTask | None] = relationship()

    __table_args__ = (
        UniqueConstraint("dataset_id", "image_path", name="uq_dataset_splits_image"),
        CheckConstraint(
            "split_type IN ('train', 'val', 'test')",
            name="ck_dataset_splits_type",
        ),
        CheckConstraint(
            "session_id IS NOT NULL OR split_type = 'train'",
            name="ck_dataset_splits_web_train_only",
        ),
        CheckConstraint(
            "image_path NOT LIKE '/%' AND image_path NOT LIKE '%:%' "
            "AND label_path NOT LIKE '/%' AND label_path NOT LIKE '%:%'",
            name="ck_dataset_splits_paths_relative",
        ),
        Index("ix_dataset_splits_session", "dataset_id", "session_id", "split_type"),
    )


# --------------------------------------------------------------------------
# Domain 3: Training, Evaluation & Benchmarks
# --------------------------------------------------------------------------
class TrainingJob(Base, TimestampMixin):
    """Subprocess Ultralytics FP32 training job tied to a frozen Dataset."""

    __tablename__ = "training_jobs"

    job_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.dataset_id", name="fk_training_jobs_dataset_id"),
        nullable=False,
    )
    base_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.model_id", name="fk_training_jobs_base_model_id")
    )
    created_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.user_id", name="fk_training_jobs_created_by")
    )
    scale: Mapped[str] = mapped_column(Text, nullable=False)
    epochs: Mapped[int] = mapped_column(Integer, nullable=False)
    imgsz: Mapped[int] = mapped_column(Integer, nullable=False)
    batch: Mapped[int] = mapped_column(Integer, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    rect: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    amp: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    half: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default="queued", server_default=text("'queued'")
    )
    pid: Mapped[int | None] = mapped_column(Integer)
    run_dir: Mapped[str] = mapped_column(Text, nullable=False)
    results_csv_path: Mapped[str | None] = mapped_column(Text)
    git_commit: Mapped[str] = mapped_column(Text, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    error_message: Mapped[str | None] = mapped_column(Text)

    dataset: Mapped[Dataset] = relationship()
    base_model: Mapped[ModelVersion | None] = relationship(
        foreign_keys=[base_model_id]
    )
    creator: Mapped[User | None] = relationship()

    __table_args__ = (
        UniqueConstraint("run_dir", name="uq_training_jobs_run_dir"),
        CheckConstraint("scale IN ('n', 's', 'm')", name="ck_training_jobs_scale"),
        CheckConstraint("epochs > 0", name="ck_training_jobs_epochs_positive"),
        CheckConstraint("imgsz >= 320", name="ck_training_jobs_imgsz_min"),
        CheckConstraint("batch > 0", name="ck_training_jobs_batch_positive"),
        CheckConstraint("amp = false", name="ck_training_jobs_amp_false"),
        CheckConstraint("half = false", name="ck_training_jobs_half_false"),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_training_jobs_status",
        ),
        CheckConstraint(
            "run_dir NOT LIKE '/%' AND run_dir NOT LIKE '%:%'",
            name="ck_training_jobs_run_dir_relative",
        ),
        CheckConstraint(
            "results_csv_path IS NULL OR "
            "(results_csv_path NOT LIKE '/%' AND results_csv_path NOT LIKE '%:%')",
            name="ck_training_jobs_results_csv_relative",
        ),
        Index(
            "uq_training_jobs_single_active",
            text("(1)"),
            unique=True,
            postgresql_where=text("status = 'running'"),
            sqlite_where=text("status = 'running'"),
        ),
        Index("ix_training_jobs_dataset_id", "dataset_id"),
    )

    @validates("run_dir", "results_csv_path")
    def _relative_paths(self, key: str, value: str | None) -> str | None:
        return _require_relative_or_none(value, key)


class HardwareConfig(Base, CreatedMixin):
    """Benchmark hardware/software environment specification."""

    __tablename__ = "hardware_configs"

    config_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gpu: Mapped[str | None] = mapped_column(Text)
    cpu: Mapped[str | None] = mapped_column(Text)
    ram_gb: Mapped[int | None] = mapped_column(Integer)
    os: Mapped[str | None] = mapped_column(Text)
    cuda_version: Mapped[str | None] = mapped_column(Text)
    pytorch_version: Mapped[str | None] = mapped_column(Text)
    opencv_version: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index(
            "ix_hardware_configs_fingerprint",
            "gpu",
            "cpu",
            "ram_gb",
            "os",
            "cuda_version",
            "pytorch_version",
            "opencv_version",
        ),
    )


class EvaluationRun(Base, CreatedMixin):
    """Append-only thesis benchmark execution (Experiments E1..E4)."""

    __tablename__ = "evaluation_runs"

    run_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_code: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.dataset_id"))
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_sessions.session_id")
    )
    clip_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_clips.clip_id", name="fk_evaluation_runs_clip_id")
    )
    training_job_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "training_jobs.job_id", name="fk_evaluation_runs_training_job_id"
        )
    )
    split_name: Mapped[str | None] = mapped_column(Text)
    clip_ref: Mapped[str | None] = mapped_column(Text)
    detector_model_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.model_id"), nullable=False
    )
    tracker_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.model_id")
    )
    config_id: Mapped[int | None] = mapped_column(
        ForeignKey("hardware_configs.config_id")
    )
    executed_by: Mapped[int | None] = mapped_column(ForeignKey("users.user_id"))
    precision: Mapped[float | None] = mapped_column(REAL)
    recall: Mapped[float | None] = mapped_column(REAL)
    f1_score: Mapped[float | None] = mapped_column(REAL)
    map_50: Mapped[float | None] = mapped_column(REAL)
    map_50_95: Mapped[float | None] = mapped_column(REAL)
    mota: Mapped[float | None] = mapped_column(REAL)
    idf1: Mapped[float | None] = mapped_column(REAL)
    id_switches: Mapped[int | None] = mapped_column(Integer)
    gt_tracks: Mapped[int | None] = mapped_column(Integer)
    id_switch_rate: Mapped[float | None] = mapped_column(REAL)
    avg_fps: Mapped[float | None] = mapped_column(REAL)
    latency_ms: Mapped[float | None] = mapped_column(REAL)
    latency_p50_ms: Mapped[float | None] = mapped_column(REAL)
    latency_p95_ms: Mapped[float | None] = mapped_column(REAL)
    latency_p99_ms: Mapped[float | None] = mapped_column(REAL)
    eval_params_json: Mapped[dict | None] = mapped_column(JSONType)
    size_bucket_metrics_json: Mapped[dict | None] = mapped_column(JSONType)
    per_condition_metrics_json: Mapped[dict | None] = mapped_column(JSONType)
    confusion_matrix_json: Mapped[dict | list | None] = mapped_column(JSONType)
    config_hash: Mapped[str | None] = mapped_column(String(64))
    run_at: Mapped[datetime] = mapped_column(
        UTCDateTime, server_default=func.now(), nullable=False
    )

    detector_model: Mapped[ModelVersion] = relationship(foreign_keys=[detector_model_id])
    tracker_model: Mapped[ModelVersion | None] = relationship(
        foreign_keys=[tracker_model_id]
    )
    metrics_by_class: Mapped[list[EvaluationMetricByClass]] = relationship(
        back_populates="evaluation_run"
    )
    count_validations: Mapped[list[CountValidation]] = relationship(
        back_populates="evaluation_run"
    )

    __table_args__ = (
        CheckConstraint(
            "experiment_code IN ('E1', 'E2', 'E3', 'E4')",
            name="ck_evaluation_runs_experiment",
        ),
        CheckConstraint(
            "split_name IS NULL OR split_name IN ('val', 'test', 'clip')",
            name="ck_evaluation_runs_split_name",
        ),
        CheckConstraint(
            "dataset_id IS NOT NULL OR clip_ref IS NOT NULL OR clip_id IS NOT NULL",
            name="ck_evaluation_runs_target",
        ),
        CheckConstraint(
            "clip_ref IS NULL OR (clip_ref NOT LIKE '/%' AND clip_ref NOT LIKE '%:%')",
            name="ck_evaluation_runs_clip_relative",
        ),
        Index("ix_evaluation_runs_experiment", "experiment_code", "run_at"),
    )


class EvaluationMetricByClass(Base, CreatedMixin):
    """Per-class detection benchmark breakdown for an EvaluationRun."""

    __tablename__ = "evaluation_metrics_by_class"

    metric_id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.run_id"), nullable=False
    )
    class_id: Mapped[int] = mapped_column(
        ForeignKey("object_classes.class_id"), nullable=False
    )
    precision: Mapped[float | None] = mapped_column(REAL)
    recall: Mapped[float | None] = mapped_column(REAL)
    f1_score: Mapped[float | None] = mapped_column(REAL)
    map_50: Mapped[float | None] = mapped_column(REAL)
    map_50_95: Mapped[float | None] = mapped_column(REAL)

    evaluation_run: Mapped[EvaluationRun] = relationship(
        back_populates="metrics_by_class"
    )
    object_class: Mapped[ObjectClass] = relationship()

    __table_args__ = (
        UniqueConstraint("run_id", "class_id", name="uq_eval_metrics_run_class"),
    )


class CountValidation(Base, CreatedMixin):
    """Manual ground-truth vs. system output counts (accuracy_pct via v_count_validations)."""

    __tablename__ = "count_validations"

    validation_id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.run_id"), nullable=False
    )
    class_id: Mapped[int] = mapped_column(
        ForeignKey("object_classes.class_id"), nullable=False
    )
    direction: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'TOTAL'")
    )
    manual_ground_truth_count: Mapped[int] = mapped_column(Integer, nullable=False)
    system_output_count: Mapped[int] = mapped_column(Integer, nullable=False)

    evaluation_run: Mapped[EvaluationRun] = relationship(
        back_populates="count_validations"
    )
    object_class: Mapped[ObjectClass] = relationship()

    __table_args__ = (
        UniqueConstraint(
            "run_id", "class_id", "direction", name="uq_count_validations_run_class_dir"
        ),
        CheckConstraint(
            "direction IN ('IN', 'OUT', 'TOTAL')",
            name="ck_count_validations_direction",
        ),
        CheckConstraint(
            "manual_ground_truth_count >= 0 AND system_output_count >= 0",
            name="ck_count_validations_non_negative",
        ),
    )
