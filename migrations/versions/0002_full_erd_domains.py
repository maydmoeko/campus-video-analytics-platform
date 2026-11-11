"""add full 4-domain ERD tables and count validations view

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-11

Adds the remaining 11 tables across Domains 0, 1, 2, and 3:
  * Domain 0 (RBAC): roles (seeded), users
  * Domain 1 (Edge): edge_devices + cameras.edge_device_id FK
  * Domain 2 (Datasets): video_sessions, datasets, annotators, dataset_splits
  * Domain 3 (Evaluation): hardware_configs, evaluation_runs,
      evaluation_metrics_by_class, count_validations + view v_count_validations
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

BigIntPK = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
InetType = sa.String(45).with_variant(postgresql.INET(), "postgresql")

MODIFIED_AT_TABLES_0002 = (
    "roles",
    "users",
    "edge_devices",
    "video_sessions",
    "datasets",
    "annotators",
)

ROLES = (
    ("Admin", "Full access to pipeline, models, cameras, and user administration"),
    ("Operator", "Operate live streams, counting lines, and analytics exports"),
    ("Viewer", "Read-only access to live counters and historical traffic reports"),
)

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
"""


def _tz() -> sa.DateTime:
    return sa.DateTime(timezone=True)


def _created_at() -> sa.Column:
    return sa.Column("created_at", _tz(), server_default=sa.func.now(), nullable=False)


def _modified_at() -> sa.Column:
    return sa.Column("modified_at", _tz(), server_default=sa.func.now(), nullable=False)


def _deleted_at() -> sa.Column:
    return sa.Column("deleted_at", _tz(), nullable=True)


def upgrade() -> None:
    is_pg = op.get_context().dialect.name == "postgresql"

    # ---- Domain 0: roles & users ----------------------------------------
    roles = op.create_table(
        "roles",
        sa.Column("role_id", sa.Integer(), nullable=False),
        sa.Column("role_name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        _created_at(),
        _modified_at(),
        sa.PrimaryKeyConstraint("role_id"),
        sa.UniqueConstraint("role_name", name="uq_roles_role_name"),
        sa.CheckConstraint(
            "role_name IN ('Admin', 'Operator', 'Viewer')",
            name="ck_roles_role_name",
        ),
    )
    op.bulk_insert(
        roles,
        [{"role_name": rname, "description": desc} for rname, desc in ROLES],
    )

    op.create_table(
        "users",
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("role_id", sa.Integer(), nullable=False),
        sa.Column("username", sa.Text(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column(
            "is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False
        ),
        _created_at(),
        _modified_at(),
        _deleted_at(),
        sa.ForeignKeyConstraint(["role_id"], ["roles.role_id"]),
        sa.PrimaryKeyConstraint("user_id"),
    )
    op.create_index(
        "ux_users_username",
        "users",
        [sa.text("lower(username)")],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )
    op.create_index(
        "ux_users_email",
        "users",
        [sa.text("lower(email)")],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )
    op.create_index("ix_users_role_id", "users", ["role_id"])

    # ---- Domain 1 Extension: edge_devices & cameras.edge_device_id ------
    op.create_table(
        "edge_devices",
        sa.Column("edge_device_id", sa.Integer(), nullable=False),
        sa.Column("device_type", sa.Text(), nullable=False),
        sa.Column("ip_address", InetType, nullable=False),
        sa.Column(
            "status", sa.Text(), server_default=sa.text("'active'"), nullable=False
        ),
        _created_at(),
        _modified_at(),
        _deleted_at(),
        sa.PrimaryKeyConstraint("edge_device_id"),
        sa.CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance')",
            name="ck_edge_devices_status",
        ),
    )
    op.create_index(
        "ux_edge_devices_ip",
        "edge_devices",
        ["ip_address"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )

    with op.batch_alter_table("cameras") as batch_op:
        batch_op.add_column(sa.Column("edge_device_id", sa.Integer(), nullable=True))
        batch_op.create_foreign_key(
            "fk_cameras_edge_device_id",
            "edge_devices",
            ["edge_device_id"],
            ["edge_device_id"],
        )
        batch_op.create_index("ix_cameras_edge_device_id", ["edge_device_id"])

    # ---- Domain 2: video_sessions, datasets, annotators, dataset_splits -
    op.create_table(
        "video_sessions",
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("camera_id", sa.Integer(), nullable=True),
        sa.Column("session_code", sa.Text(), nullable=False),
        sa.Column("source_dir", sa.Text(), nullable=False),
        sa.Column("start_time", _tz(), nullable=False),
        sa.Column("end_time", _tz(), nullable=True),
        sa.Column("fps", sa.REAL(), nullable=True),
        sa.Column("resolution_width", sa.Integer(), nullable=True),
        sa.Column("resolution_height", sa.Integer(), nullable=True),
        sa.Column("weather_conditions", sa.Text(), nullable=True),
        sa.Column("video_codec", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        _created_at(),
        _modified_at(),
        _deleted_at(),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.camera_id"]),
        sa.PrimaryKeyConstraint("session_id"),
        sa.CheckConstraint(
            "source_dir NOT LIKE '/%' AND source_dir NOT LIKE '%:%'",
            name="ck_video_sessions_source_dir_relative",
        ),
    )
    op.create_index(
        "ux_video_sessions_code",
        "video_sessions",
        ["session_code"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )
    op.create_index("ix_video_sessions_camera_id", "video_sessions", ["camera_id"])

    op.create_table(
        "datasets",
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("created_by", sa.Integer(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("data_yaml_path", sa.Text(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        _created_at(),
        _modified_at(),
        _deleted_at(),
        sa.ForeignKeyConstraint(["created_by"], ["users.user_id"]),
        sa.PrimaryKeyConstraint("dataset_id"),
        sa.CheckConstraint(
            "data_yaml_path NOT LIKE '/%' AND data_yaml_path NOT LIKE '%:%'",
            name="ck_datasets_yaml_relative",
        ),
    )
    op.create_index(
        "ux_datasets_name_version",
        "datasets",
        ["name", "version"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "annotators",
        sa.Column("annotator_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        _created_at(),
        _modified_at(),
        _deleted_at(),
        sa.PrimaryKeyConstraint("annotator_id"),
    )
    op.create_index(
        "ux_annotators_name",
        "annotators",
        [sa.text("lower(name)")],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "dataset_splits",
        sa.Column("split_id", BigIntPK, nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=True),
        sa.Column("split_type", sa.Text(), nullable=False),
        sa.Column("image_path", sa.Text(), nullable=False),
        sa.Column("label_path", sa.Text(), nullable=False),
        _created_at(),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.dataset_id"]),
        sa.ForeignKeyConstraint(["session_id"], ["video_sessions.session_id"]),
        sa.PrimaryKeyConstraint("split_id"),
        sa.UniqueConstraint("dataset_id", "image_path", name="uq_dataset_splits_image"),
        sa.CheckConstraint(
            "split_type IN ('train', 'val', 'test')",
            name="ck_dataset_splits_type",
        ),
        sa.CheckConstraint(
            "session_id IS NOT NULL OR split_type = 'train'",
            name="ck_dataset_splits_web_train_only",
        ),
        sa.CheckConstraint(
            "image_path NOT LIKE '/%' AND image_path NOT LIKE '%:%' "
            "AND label_path NOT LIKE '/%' AND label_path NOT LIKE '%:%'",
            name="ck_dataset_splits_paths_relative",
        ),
    )
    op.create_index(
        "ix_dataset_splits_session",
        "dataset_splits",
        ["dataset_id", "session_id", "split_type"],
    )

    # ---- Domain 3: hardware_configs, evaluation_runs, metrics, counts ---
    op.create_table(
        "hardware_configs",
        sa.Column("config_id", sa.Integer(), nullable=False),
        sa.Column("gpu", sa.Text(), nullable=True),
        sa.Column("cpu", sa.Text(), nullable=True),
        sa.Column("ram_gb", sa.Integer(), nullable=True),
        sa.Column("os", sa.Text(), nullable=True),
        sa.Column("cuda_version", sa.Text(), nullable=True),
        sa.Column("pytorch_version", sa.Text(), nullable=True),
        sa.Column("opencv_version", sa.Text(), nullable=True),
        _created_at(),
        sa.PrimaryKeyConstraint("config_id"),
    )

    op.create_table(
        "evaluation_runs",
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("experiment_code", sa.Text(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=True),
        sa.Column("session_id", sa.Integer(), nullable=True),
        sa.Column("clip_ref", sa.Text(), nullable=True),
        sa.Column("detector_model_id", sa.Integer(), nullable=False),
        sa.Column("tracker_model_id", sa.Integer(), nullable=True),
        sa.Column("config_id", sa.Integer(), nullable=True),
        sa.Column("executed_by", sa.Integer(), nullable=True),
        sa.Column("precision", sa.REAL(), nullable=True),
        sa.Column("recall", sa.REAL(), nullable=True),
        sa.Column("f1_score", sa.REAL(), nullable=True),
        sa.Column("map_50", sa.REAL(), nullable=True),
        sa.Column("map_50_95", sa.REAL(), nullable=True),
        sa.Column("mota", sa.REAL(), nullable=True),
        sa.Column("idf1", sa.REAL(), nullable=True),
        sa.Column("id_switches", sa.Integer(), nullable=True),
        sa.Column("gt_tracks", sa.Integer(), nullable=True),
        sa.Column("id_switch_rate", sa.REAL(), nullable=True),
        sa.Column("avg_fps", sa.REAL(), nullable=True),
        sa.Column("latency_ms", sa.REAL(), nullable=True),
        sa.Column("run_at", _tz(), server_default=sa.func.now(), nullable=False),
        _created_at(),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.dataset_id"]),
        sa.ForeignKeyConstraint(["session_id"], ["video_sessions.session_id"]),
        sa.ForeignKeyConstraint(["detector_model_id"], ["model_versions.model_id"]),
        sa.ForeignKeyConstraint(["tracker_model_id"], ["model_versions.model_id"]),
        sa.ForeignKeyConstraint(["config_id"], ["hardware_configs.config_id"]),
        sa.ForeignKeyConstraint(["executed_by"], ["users.user_id"]),
        sa.PrimaryKeyConstraint("run_id"),
        sa.CheckConstraint(
            "experiment_code IN ('E1', 'E2', 'E3', 'E4')",
            name="ck_evaluation_runs_experiment",
        ),
        sa.CheckConstraint(
            "dataset_id IS NOT NULL OR clip_ref IS NOT NULL",
            name="ck_evaluation_runs_target",
        ),
        sa.CheckConstraint(
            "clip_ref IS NULL OR (clip_ref NOT LIKE '/%' AND clip_ref NOT LIKE '%:%')",
            name="ck_evaluation_runs_clip_relative",
        ),
    )
    op.create_index(
        "ix_evaluation_runs_experiment",
        "evaluation_runs",
        ["experiment_code", "run_at"],
    )

    op.create_table(
        "evaluation_metrics_by_class",
        sa.Column("metric_id", BigIntPK, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=False),
        sa.Column("precision", sa.REAL(), nullable=True),
        sa.Column("recall", sa.REAL(), nullable=True),
        sa.Column("f1_score", sa.REAL(), nullable=True),
        sa.Column("map_50", sa.REAL(), nullable=True),
        sa.Column("map_50_95", sa.REAL(), nullable=True),
        _created_at(),
        sa.ForeignKeyConstraint(["run_id"], ["evaluation_runs.run_id"]),
        sa.ForeignKeyConstraint(["class_id"], ["object_classes.class_id"]),
        sa.PrimaryKeyConstraint("metric_id"),
        sa.UniqueConstraint("run_id", "class_id", name="uq_eval_metrics_run_class"),
    )

    op.create_table(
        "count_validations",
        sa.Column("validation_id", BigIntPK, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=False),
        sa.Column(
            "direction", sa.Text(), server_default=sa.text("'TOTAL'"), nullable=False
        ),
        sa.Column("manual_ground_truth_count", sa.Integer(), nullable=False),
        sa.Column("system_output_count", sa.Integer(), nullable=False),
        _created_at(),
        sa.ForeignKeyConstraint(["run_id"], ["evaluation_runs.run_id"]),
        sa.ForeignKeyConstraint(["class_id"], ["object_classes.class_id"]),
        sa.PrimaryKeyConstraint("validation_id"),
        sa.UniqueConstraint(
            "run_id", "class_id", "direction", name="uq_count_validations_run_class_dir"
        ),
        sa.CheckConstraint(
            "direction IN ('IN', 'OUT', 'TOTAL')",
            name="ck_count_validations_direction",
        ),
        sa.CheckConstraint(
            "manual_ground_truth_count >= 0 AND system_output_count >= 0",
            name="ck_count_validations_non_negative",
        ),
    )

    op.execute(COUNT_VALIDATIONS_VIEW_SQL)

    if is_pg:
        for table in MODIFIED_AT_TABLES_0002:
            op.execute(
                f"CREATE TRIGGER trg_{table}_modified_at BEFORE UPDATE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION set_modified_at()"
            )


def downgrade() -> None:
    op.execute("DROP VIEW IF EXISTS v_count_validations")

    op.drop_table("count_validations")
    op.drop_table("evaluation_metrics_by_class")
    op.drop_table("evaluation_runs")
    op.drop_table("hardware_configs")

    op.drop_table("dataset_splits")
    op.drop_table("annotators")
    op.drop_table("datasets")
    op.drop_table("video_sessions")

    with op.batch_alter_table("cameras") as batch_op:
        batch_op.drop_index("ix_cameras_edge_device_id")
        batch_op.drop_constraint("fk_cameras_edge_device_id", type_="foreignkey")
        batch_op.drop_column("edge_device_id")

    op.drop_table("edge_devices")
    op.drop_table("users")
    op.drop_table("roles")
