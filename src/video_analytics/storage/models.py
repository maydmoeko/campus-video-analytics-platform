"""SQLAlchemy 2.0 ORM models -- seminar-2 subset of the platform schema.

Tables: object_classes, cameras, model_versions, counting_lines,
        pipeline_runs, tracks, detection_events.

Design notes
  * PostgreSQL is the primary database; the same models create_all() cleanly on
    SQLite for unit tests (JSONB/BIGSERIAL need dialect variants, see below).
  * Every timestamp is timezone-aware UTC. UTCDateTime refuses naive datetimes
    and re-attaches UTC when SQLite hands back naive values.
  * created_at / modified_at / deleted_at policy (see docs/schema_seminar2.sql):
      TimestampMixin + SoftDeleteMixin -> cameras
      TimestampMixin                   -> object_classes, model_versions,
                                          counting_lines, pipeline_runs, tracks
      CreatedMixin                     -> detection_events (append-only)
  * In PostgreSQL modified_at is also maintained by a trigger, so raw SQL and
    bulk UPDATEs are covered. onupdate= below covers the ORM and SQLite tests.
  * Constraint and index names are explicit so models, the SQL file and the
    Alembic migration all agree.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from sqlalchemy import (
    REAL,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    TypeDecorator,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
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
# SQLite only auto-increments a column declared exactly INTEGER PRIMARY KEY.
BigIntPK = BigInteger().with_variant(Integer(), "sqlite")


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


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class ObjectClass(Base, TimestampMixin):
    """Fixed COCO-aligned class order (0..5), seeded by the migration."""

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

    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_model_versions_name_version"),
        CheckConstraint("kind IN ('detector', 'tracker')", name="ck_model_versions_kind"),
        CheckConstraint(
            "weights_path IS NULL OR "
            "(weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%')",
            name="ck_model_versions_weights_path_relative",
        ),
    )

    @validates("weights_path")
    def _relative_weights(self, _key: str, value: str | None) -> str | None:
        if value is not None and not _is_relative_path(value):
            raise ValueError("weights_path must be relative, e.g. models/weights/x.pt")
        return value


class CountingLine(Base, TimestampMixin):
    """Virtual counting line. Active while deactivated_at IS NULL.

    coordinates are pixels of a frame_width x frame_height frame.
    in_direction, with endpoints A -> B and cross = (B-A) x (P-A):
      'positive': IN = crossing from the cross < 0 side to the cross > 0 side
      'negative': IN = crossing from the cross > 0 side to the cross < 0 side
    """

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
    """One execution of detector + tracker over one source.

    ByteTrack IDs restart every run, so tracks are identified by
    (pipeline_run_id, tracker_track_id). recorded_start_at is the wall-clock
    time of frame 0 (video start time for files, run start for live streams).
    The detector must reference a model_versions row with kind='detector' and
    the tracker one with kind='tracker'; this is checked in the repository
    layer (a cross-table CHECK is not possible).
    """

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
    """One tracked object within one run.

    class_id is the track's final class (majority vote, set when it closes).
    """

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
    """Append-only line-crossing event.

    event_timestamp has no default: the pipeline supplies
    recorded_start_at + video_time_s, which is also right for offline video.
    created_at - event_timestamp is the pipeline lag measured in E4.
    UNIQUE (track_id, line_id) enforces "each object is counted once".
    """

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

