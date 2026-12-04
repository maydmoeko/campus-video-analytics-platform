"""add hot foreign-key indexes across evaluation_runs, model_versions, pipeline_runs, and dataset_splits

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-04

Zero-downtime Expand/Contract schema upgrade (`SPEC-011`, `[REQ-011-08]`):
  * Adds B-tree indexes on unindexed foreign keys across `evaluation_runs` (7),
    `model_versions` (3), `pipeline_runs` (4), and `dataset_splits` (3) so 3NF joins
    and `ON DELETE CASCADE` checks avoid sequential table scans.
  * For multi-million-row online maintenance windows, equivalent `CREATE INDEX CONCURRENTLY`
    DDL is documented in `docs/runbooks/deployment-and-operations.md`.
"""

from __future__ import annotations

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

_HOT_FK_INDEXES: tuple[tuple[str, str, list[str]], ...] = (
    # evaluation_runs (Domain 3)
    ("ix_evaluation_runs_dataset_id", "evaluation_runs", ["dataset_id"]),
    ("ix_evaluation_runs_detector_model_id", "evaluation_runs", ["detector_model_id"]),
    ("ix_evaluation_runs_tracker_model_id", "evaluation_runs", ["tracker_model_id"]),
    ("ix_evaluation_runs_training_job_id", "evaluation_runs", ["training_job_id"]),
    ("ix_evaluation_runs_session_id", "evaluation_runs", ["session_id"]),
    ("ix_evaluation_runs_clip_id", "evaluation_runs", ["clip_id"]),
    ("ix_evaluation_runs_config_id", "evaluation_runs", ["config_id"]),
    # model_versions (Domain 1)
    ("ix_model_versions_training_job_id", "model_versions", ["training_job_id"]),
    ("ix_model_versions_dataset_id", "model_versions", ["dataset_id"]),
    ("ix_model_versions_parent_model_id", "model_versions", ["parent_model_id"]),
    # pipeline_runs (Domain 1)
    ("ix_pipeline_runs_detector_model_id", "pipeline_runs", ["detector_model_id"]),
    ("ix_pipeline_runs_tracker_model_id", "pipeline_runs", ["tracker_model_id"]),
    ("ix_pipeline_runs_session_id", "pipeline_runs", ["session_id"]),
    ("ix_pipeline_runs_clip_id", "pipeline_runs", ["clip_id"]),
    # dataset_splits (Domain 2)
    ("ix_dataset_splits_session_id", "dataset_splits", ["session_id"]),
    ("ix_dataset_splits_clip_id", "dataset_splits", ["clip_id"]),
    ("ix_dataset_splits_annotation_task_id", "dataset_splits", ["annotation_task_id"]),
)


def upgrade() -> None:
    for idx_name, table_name, columns in _HOT_FK_INDEXES:
        op.create_index(idx_name, table_name, columns)


def downgrade() -> None:
    for idx_name, table_name, _columns in reversed(_HOT_FK_INDEXES):
        op.drop_index(idx_name, table_name=table_name)
