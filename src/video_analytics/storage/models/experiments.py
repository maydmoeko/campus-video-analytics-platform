"""Domain 3 ORM models: Training Jobs, Hardware Configs & E1..E4 Evaluation Runs (`[REQ-011-01]`)."""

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
    JSONType,
    TimestampMixin,
    UTCDateTime,
    _require_relative_or_none,
)
from video_analytics.storage.models.datasets import Dataset
from video_analytics.storage.models.operations import ModelVersion, ObjectClass
from video_analytics.storage.models.rbac import User


class TrainingJob(Base, TimestampMixin):
    """Subprocess Ultralytics FP32/AMP training job tied to a frozen Dataset."""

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
    allow_tensor_core_amp: Mapped[bool] = mapped_column(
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
        CheckConstraint(
            "amp = false OR allow_tensor_core_amp = true",
            name="ck_training_jobs_amp_false",
        ),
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
        Index("ix_evaluation_runs_dataset_id", "dataset_id"),
        Index("ix_evaluation_runs_detector_model_id", "detector_model_id"),
        Index("ix_evaluation_runs_tracker_model_id", "tracker_model_id"),
        Index("ix_evaluation_runs_training_job_id", "training_job_id"),
        Index("ix_evaluation_runs_session_id", "session_id"),
        Index("ix_evaluation_runs_clip_id", "clip_id"),
        Index("ix_evaluation_runs_config_id", "config_id"),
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


__all__ = [
    "CountValidation",
    "EvaluationMetricByClass",
    "EvaluationRun",
    "HardwareConfig",
    "TrainingJob",
]
