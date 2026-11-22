"""add ML lifecycle traceability tables, CVAT tasks, training jobs, and auth lockout

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-15

Extends Domain 0..3 schemas for SPEC-005:
  * New tables: video_clips, annotation_tasks, training_jobs (with PG set_modified_at triggers)
  * Extended columns: video_sessions, datasets, dataset_splits, model_versions,
      evaluation_runs, pipeline_runs, users
  * Composite hardware_configs fingerprint index & single active running training job guard
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

MODIFIED_AT_TABLES_0003 = (
    "video_clips",
    "annotation_tasks",
    "training_jobs",
)


def _tz() -> sa.DateTime:
    return sa.DateTime(timezone=True)


def _created_at() -> sa.Column:
    return sa.Column("created_at", _tz(), server_default=sa.func.now(), nullable=False)


def _modified_at() -> sa.Column:
    return sa.Column("modified_at", _tz(), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    is_pg = op.get_context().dialect.name == "postgresql"

    # 1. video_clips
    op.create_table(
        "video_clips",
        sa.Column("clip_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("fps", sa.REAL(), nullable=False),
        sa.Column("duration_s", sa.REAL(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("frame_count", sa.Integer(), nullable=False),
        _created_at(),
        _modified_at(),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["video_sessions.session_id"],
            name="fk_video_clips_session_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("clip_id"),
        sa.UniqueConstraint("file_path", name="uq_video_clips_file_path"),
        sa.CheckConstraint(
            "file_path NOT LIKE '/%' AND file_path NOT LIKE '%:%'",
            name="ck_video_clips_file_path_relative",
        ),
        sa.CheckConstraint("fps > 0", name="ck_video_clips_fps_positive"),
        sa.CheckConstraint("duration_s >= 0", name="ck_video_clips_duration_non_negative"),
        sa.CheckConstraint(
            "width > 0 AND height > 0", name="ck_video_clips_resolution_positive"
        ),
        sa.CheckConstraint(
            "frame_count >= 0", name="ck_video_clips_frame_count_non_negative"
        ),
    )
    op.create_index("ix_video_clips_session_id", "video_clips", ["session_id"])

    # 2. video_sessions
    op.add_column("video_sessions", sa.Column("time_block", sa.Text(), nullable=True))
    op.add_column("video_sessions", sa.Column("condition_tag", sa.Text(), nullable=True))

    # 3. datasets
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.add_column(
            sa.Column(
                "status",
                sa.Text(),
                server_default=sa.text("'draft'"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column("parent_dataset_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("manifest_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(sa.Column("split_seed", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("frozen_at", _tz(), nullable=True))
        batch_op.create_foreign_key(
            "fk_datasets_parent_dataset_id",
            "datasets",
            ["parent_dataset_id"],
            ["dataset_id"],
        )
        batch_op.create_check_constraint(
            "ck_datasets_status",
            "status IN ('draft', 'frozen', 'archived')",
        )

    # 4. annotation_tasks
    op.create_table(
        "annotation_tasks",
        sa.Column("task_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("clip_id", sa.Integer(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=True),
        sa.Column("split_purpose", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'pending_extract'"),
            nullable=False,
        ),
        sa.Column("cvat_task_id", sa.Integer(), nullable=True),
        sa.Column("cvat_project_name", sa.Text(), nullable=True),
        sa.Column("prelabel_model_id", sa.Integer(), nullable=True),
        sa.Column(
            "prelabel_used_sahi",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("prelabel_snapshot_dir", sa.Text(), nullable=True),
        sa.Column("cvat_export_zip_path", sa.Text(), nullable=True),
        sa.Column("frame_count", sa.Integer(), nullable=True),
        sa.Column("labeled_frames", sa.Integer(), nullable=True),
        sa.Column("box_count", sa.Integer(), nullable=True),
        sa.Column("precision_prelabel", sa.REAL(), nullable=True),
        sa.Column("recall_prelabel", sa.REAL(), nullable=True),
        sa.Column("edit_rate_union", sa.REAL(), nullable=True),
        sa.Column("fn_added_rate", sa.REAL(), nullable=True),
        sa.Column("fp_deleted_rate", sa.REAL(), nullable=True),
        sa.Column("iaa_f1_50", sa.REAL(), nullable=True),
        sa.Column("iaa_cohen_kappa", sa.REAL(), nullable=True),
        _created_at(),
        _modified_at(),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["video_sessions.session_id"],
            name="fk_annotation_tasks_session_id",
        ),
        sa.ForeignKeyConstraint(
            ["clip_id"], ["video_clips.clip_id"], name="fk_annotation_tasks_clip_id"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.dataset_id"],
            name="fk_annotation_tasks_dataset_id",
        ),
        sa.ForeignKeyConstraint(
            ["prelabel_model_id"],
            ["model_versions.model_id"],
            name="fk_annotation_tasks_prelabel_model_id",
        ),
        sa.PrimaryKeyConstraint("task_id"),
        sa.CheckConstraint(
            "split_purpose IN ('train', 'val', 'test', 'audit')",
            name="ck_annotation_tasks_split_purpose",
        ),
        sa.CheckConstraint(
            "status IN ('pending_extract', 'prelabeled', 'in_cvat', 'imported', 'verified', 'rejected')",
            name="ck_annotation_tasks_status",
        ),
        sa.CheckConstraint(
            "split_purpose != 'test' OR (prelabel_model_id IS NULL AND prelabel_used_sahi = false)",
            name="ck_annotation_tasks_test_no_prelabel",
        ),
        sa.CheckConstraint(
            "prelabel_snapshot_dir IS NULL OR "
            "(prelabel_snapshot_dir NOT LIKE '/%' AND prelabel_snapshot_dir NOT LIKE '%:%')",
            name="ck_annotation_tasks_snapshot_relative",
        ),
        sa.CheckConstraint(
            "cvat_export_zip_path IS NULL OR "
            "(cvat_export_zip_path NOT LIKE '/%' AND cvat_export_zip_path NOT LIKE '%:%')",
            name="ck_annotation_tasks_zip_relative",
        ),
    )
    op.create_index(
        "ix_annotation_tasks_session_split",
        "annotation_tasks",
        ["session_id", "split_purpose"],
    )
    op.create_index("ix_annotation_tasks_clip_id", "annotation_tasks", ["clip_id"])

    # 5. dataset_splits
    with op.batch_alter_table("dataset_splits") as batch_op:
        batch_op.add_column(sa.Column("clip_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("annotation_task_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("condition_tag", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("label_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_dataset_splits_clip_id", "video_clips", ["clip_id"], ["clip_id"]
        )
        batch_op.create_foreign_key(
            "fk_dataset_splits_annotation_task_id",
            "annotation_tasks",
            ["annotation_task_id"],
            ["task_id"],
        )

    # 6. training_jobs
    op.create_table(
        "training_jobs",
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("base_model_id", sa.Integer(), nullable=True),
        sa.Column("created_by", sa.Integer(), nullable=True),
        sa.Column("scale", sa.Text(), nullable=False),
        sa.Column("epochs", sa.Integer(), nullable=False),
        sa.Column("imgsz", sa.Integer(), nullable=False),
        sa.Column("batch", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column(
            "rect", sa.Boolean(), server_default=sa.text("true"), nullable=False
        ),
        sa.Column(
            "amp", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column(
            "half", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'queued'"),
            nullable=False,
        ),
        sa.Column("pid", sa.Integer(), nullable=True),
        sa.Column("run_dir", sa.Text(), nullable=False),
        sa.Column("results_csv_path", sa.Text(), nullable=True),
        sa.Column("git_commit", sa.Text(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("started_at", _tz(), nullable=True),
        sa.Column("finished_at", _tz(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        _created_at(),
        _modified_at(),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.dataset_id"],
            name="fk_training_jobs_dataset_id",
        ),
        sa.ForeignKeyConstraint(
            ["base_model_id"],
            ["model_versions.model_id"],
            name="fk_training_jobs_base_model_id",
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["users.user_id"],
            name="fk_training_jobs_created_by",
        ),
        sa.PrimaryKeyConstraint("job_id"),
        sa.UniqueConstraint("run_dir", name="uq_training_jobs_run_dir"),
        sa.CheckConstraint("scale IN ('n', 's', 'm')", name="ck_training_jobs_scale"),
        sa.CheckConstraint("epochs > 0", name="ck_training_jobs_epochs_positive"),
        sa.CheckConstraint("imgsz >= 320", name="ck_training_jobs_imgsz_min"),
        sa.CheckConstraint("batch > 0", name="ck_training_jobs_batch_positive"),
        sa.CheckConstraint("amp = false", name="ck_training_jobs_amp_false"),
        sa.CheckConstraint("half = false", name="ck_training_jobs_half_false"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_training_jobs_status",
        ),
        sa.CheckConstraint(
            "run_dir NOT LIKE '/%' AND run_dir NOT LIKE '%:%'",
            name="ck_training_jobs_run_dir_relative",
        ),
        sa.CheckConstraint(
            "results_csv_path IS NULL OR "
            "(results_csv_path NOT LIKE '/%' AND results_csv_path NOT LIKE '%:%')",
            name="ck_training_jobs_results_csv_relative",
        ),
    )
    op.create_index(
        "uq_training_jobs_single_active",
        "training_jobs",
        [sa.text("(1)")],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
        sqlite_where=sa.text("status = 'running'"),
    )
    op.create_index("ix_training_jobs_dataset_id", "training_jobs", ["dataset_id"])

    # 7. model_versions
    with op.batch_alter_table("model_versions") as batch_op:
        batch_op.add_column(
            sa.Column("training_job_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("dataset_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("parent_model_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("weights_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "status",
                sa.Text(),
                server_default=sa.text("'pretrained'"),
                nullable=False,
            )
        )
        batch_op.create_foreign_key(
            "fk_model_versions_training_job_id",
            "training_jobs",
            ["training_job_id"],
            ["job_id"],
        )
        batch_op.create_foreign_key(
            "fk_model_versions_dataset_id",
            "datasets",
            ["dataset_id"],
            ["dataset_id"],
        )
        batch_op.create_foreign_key(
            "fk_model_versions_parent_model_id",
            "model_versions",
            ["parent_model_id"],
            ["model_id"],
        )
        batch_op.create_check_constraint(
            "ck_model_versions_status",
            "status IN ('pretrained', 'candidate', 'certified', 'active_live')",
        )

    # 8. pipeline_runs
    with op.batch_alter_table("pipeline_runs") as batch_op:
        batch_op.add_column(sa.Column("session_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("clip_id", sa.Integer(), nullable=True))
        batch_op.create_foreign_key(
            "fk_pipeline_runs_session_id",
            "video_sessions",
            ["session_id"],
            ["session_id"],
        )
        batch_op.create_foreign_key(
            "fk_pipeline_runs_clip_id",
            "video_clips",
            ["clip_id"],
            ["clip_id"],
        )

    # 9. hardware_configs
    op.create_index(
        "ix_hardware_configs_fingerprint",
        "hardware_configs",
        [
            "gpu",
            "cpu",
            "ram_gb",
            "os",
            "cuda_version",
            "pytorch_version",
            "opencv_version",
        ],
    )

    # 10. evaluation_runs
    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.add_column(sa.Column("split_name", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("clip_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("training_job_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("eval_params_json", JSONType, nullable=True))
        batch_op.add_column(
            sa.Column("size_bucket_metrics_json", JSONType, nullable=True)
        )
        batch_op.add_column(
            sa.Column("per_condition_metrics_json", JSONType, nullable=True)
        )
        batch_op.add_column(
            sa.Column("confusion_matrix_json", JSONType, nullable=True)
        )
        batch_op.add_column(sa.Column("latency_p50_ms", sa.REAL(), nullable=True))
        batch_op.add_column(sa.Column("latency_p95_ms", sa.REAL(), nullable=True))
        batch_op.add_column(sa.Column("latency_p99_ms", sa.REAL(), nullable=True))
        batch_op.add_column(
            sa.Column("config_hash", sa.String(length=64), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_evaluation_runs_clip_id",
            "video_clips",
            ["clip_id"],
            ["clip_id"],
        )
        batch_op.create_foreign_key(
            "fk_evaluation_runs_training_job_id",
            "training_jobs",
            ["training_job_id"],
            ["job_id"],
        )
        batch_op.create_check_constraint(
            "ck_evaluation_runs_split_name",
            "split_name IS NULL OR split_name IN ('val', 'test', 'clip')",
        )
        batch_op.drop_constraint("ck_evaluation_runs_target", type_="check")
        batch_op.create_check_constraint(
            "ck_evaluation_runs_target",
            "dataset_id IS NOT NULL OR clip_ref IS NOT NULL OR clip_id IS NOT NULL",
        )

    # 11. users
    op.add_column("users", sa.Column("last_login_at", _tz(), nullable=True))
    op.add_column(
        "users",
        sa.Column(
            "failed_login_attempts",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.add_column("users", sa.Column("locked_until", _tz(), nullable=True))

    # 12. PostgreSQL set_modified_at() triggers for new mutable tables
    if is_pg:
        for table in MODIFIED_AT_TABLES_0003:
            op.execute(
                f"CREATE TRIGGER trg_{table}_modified_at BEFORE UPDATE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION set_modified_at()"
            )


def downgrade() -> None:
    is_pg = op.get_context().dialect.name == "postgresql"

    if is_pg:
        for table in reversed(MODIFIED_AT_TABLES_0003):
            op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_modified_at ON {table}")

    # 11. users
    op.drop_column("users", "locked_until")
    op.drop_column("users", "failed_login_attempts")
    op.drop_column("users", "last_login_at")

    # 10. evaluation_runs
    with op.batch_alter_table("evaluation_runs") as batch_op:
        batch_op.drop_constraint("ck_evaluation_runs_target", type_="check")
        batch_op.create_check_constraint(
            "ck_evaluation_runs_target",
            "dataset_id IS NOT NULL OR clip_ref IS NOT NULL",
        )
        batch_op.drop_constraint("ck_evaluation_runs_split_name", type_="check")
        batch_op.drop_constraint(
            "fk_evaluation_runs_training_job_id", type_="foreignkey"
        )
        batch_op.drop_constraint("fk_evaluation_runs_clip_id", type_="foreignkey")
        for col in (
            "config_hash",
            "latency_p99_ms",
            "latency_p95_ms",
            "latency_p50_ms",
            "confusion_matrix_json",
            "per_condition_metrics_json",
            "size_bucket_metrics_json",
            "eval_params_json",
            "training_job_id",
            "clip_id",
            "split_name",
        ):
            batch_op.drop_column(col)

    # 9. hardware_configs
    op.drop_index("ix_hardware_configs_fingerprint", table_name="hardware_configs")

    # 8. pipeline_runs
    with op.batch_alter_table("pipeline_runs") as batch_op:
        batch_op.drop_constraint("fk_pipeline_runs_clip_id", type_="foreignkey")
        batch_op.drop_constraint("fk_pipeline_runs_session_id", type_="foreignkey")
        batch_op.drop_column("clip_id")
        batch_op.drop_column("session_id")

    # 7. model_versions
    with op.batch_alter_table("model_versions") as batch_op:
        batch_op.drop_constraint("ck_model_versions_status", type_="check")
        batch_op.drop_constraint(
            "fk_model_versions_parent_model_id", type_="foreignkey"
        )
        batch_op.drop_constraint("fk_model_versions_dataset_id", type_="foreignkey")
        batch_op.drop_constraint(
            "fk_model_versions_training_job_id", type_="foreignkey"
        )
        for col in (
            "status",
            "weights_sha256",
            "parent_model_id",
            "dataset_id",
            "training_job_id",
        ):
            batch_op.drop_column(col)

    # 6. training_jobs
    op.drop_index("ix_training_jobs_dataset_id", table_name="training_jobs")
    op.drop_index("uq_training_jobs_single_active", table_name="training_jobs")
    op.drop_table("training_jobs")

    # 5. dataset_splits
    with op.batch_alter_table("dataset_splits") as batch_op:
        batch_op.drop_constraint(
            "fk_dataset_splits_annotation_task_id", type_="foreignkey"
        )
        batch_op.drop_constraint("fk_dataset_splits_clip_id", type_="foreignkey")
        batch_op.drop_column("label_sha256")
        batch_op.drop_column("condition_tag")
        batch_op.drop_column("annotation_task_id")
        batch_op.drop_column("clip_id")

    # 4. annotation_tasks
    op.drop_index("ix_annotation_tasks_clip_id", table_name="annotation_tasks")
    op.drop_index("ix_annotation_tasks_session_split", table_name="annotation_tasks")
    op.drop_table("annotation_tasks")

    # 3. datasets
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.drop_constraint("ck_datasets_status", type_="check")
        batch_op.drop_constraint("fk_datasets_parent_dataset_id", type_="foreignkey")
        batch_op.drop_column("frozen_at")
        batch_op.drop_column("split_seed")
        batch_op.drop_column("manifest_sha256")
        batch_op.drop_column("parent_dataset_id")
        batch_op.drop_column("status")

    # 2. video_sessions
    op.drop_column("video_sessions", "condition_tag")
    op.drop_column("video_sessions", "time_block")

    # 1. video_clips
    op.drop_index("ix_video_clips_session_id", table_name="video_clips")
    op.drop_table("video_clips")

