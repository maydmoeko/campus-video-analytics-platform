"""add allow_tensor_core_amp guard and composite dashboard query indexes

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-04

Zero-downtime Expand/Contract schema upgrade (`SPEC-010`, `[REQ-010-08]`):
  * Adds `training_jobs.allow_tensor_core_amp` (`BOOLEAN DEFAULT false NOT NULL`)
  * Updates `ck_training_jobs_amp_false` to `amp = false OR allow_tensor_core_amp = true`
    so Pascal GP104 strictly enforces FP32 while Tensor-Core GPUs (`CC >= 7.0`) allow AMP
  * Adds `ix_dataset_splits_dataset_type` and `ix_pipeline_runs_cam_started` composite indexes
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_SQLITE_SINGLE_ACTIVE_IDX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_training_jobs_single_active "
    "ON training_jobs ((1)) WHERE status = 'running'"
)


def upgrade() -> None:
    is_sqlite = op.get_context().dialect.name == "sqlite"

    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "allow_tensor_core_amp",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )
        batch_op.drop_constraint("ck_training_jobs_amp_false", type_="check")
        batch_op.create_check_constraint(
            "ck_training_jobs_amp_false",
            "amp = false OR allow_tensor_core_amp = true",
        )

    if is_sqlite:
        op.execute(sa.text(_SQLITE_SINGLE_ACTIVE_IDX))

    op.create_index(
        "ix_dataset_splits_dataset_type",
        "dataset_splits",
        ["dataset_id", "split_type"],
    )
    op.create_index(
        "ix_pipeline_runs_cam_started",
        "pipeline_runs",
        ["camera_id", "started_at"],
    )


def downgrade() -> None:
    is_sqlite = op.get_context().dialect.name == "sqlite"

    op.drop_index("ix_pipeline_runs_cam_started", table_name="pipeline_runs")
    op.drop_index("ix_dataset_splits_dataset_type", table_name="dataset_splits")

    op.execute(sa.text("UPDATE training_jobs SET amp = false WHERE amp = true"))

    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.drop_constraint("ck_training_jobs_amp_false", type_="check")
        batch_op.drop_column("allow_tensor_core_amp")
        batch_op.create_check_constraint(
            "ck_training_jobs_amp_false",
            "amp = false",
        )

    if is_sqlite:
        op.execute(sa.text(_SQLITE_SINGLE_ACTIVE_IDX))
