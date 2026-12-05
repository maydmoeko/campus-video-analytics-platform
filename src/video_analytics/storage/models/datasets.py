"""Domain 2 ORM models: Sessions, Clips, Curated Datasets & CVAT Annotation Tasks (`[REQ-011-01]`)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    REAL,
    Boolean,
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
    SoftDeleteMixin,
    TimestampMixin,
    UTCDateTime,
    _is_relative_path,
    _require_relative_or_none,
)
from video_analytics.storage.models.operations import Camera, ModelVersion
from video_analytics.storage.models.rbac import User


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
        Index("ix_dataset_splits_dataset_type", "dataset_id", "split_type"),
        Index("ix_dataset_splits_session_id", "session_id"),
        Index("ix_dataset_splits_clip_id", "clip_id"),
        Index("ix_dataset_splits_annotation_task_id", "annotation_task_id"),
    )


__all__ = [
    "AnnotationTask",
    "Annotator",
    "Dataset",
    "DatasetSplit",
    "VideoClip",
    "VideoSession",
]
