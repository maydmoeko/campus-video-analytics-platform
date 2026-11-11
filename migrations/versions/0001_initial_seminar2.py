"""initial seminar-2 schema

Revision ID: 0001
Revises:
Create Date: 2026-11-11

Tables: object_classes, cameras, model_versions, counting_lines,
        pipeline_runs, tracks, detection_events
Hand-written to mirror video_analytics.storage.models and
docs/schema_seminar2.sql. Verify with: alembic upgrade head && alembic check
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
BigIntPK = sa.BigInteger().with_variant(sa.Integer(), "sqlite")

# Tables that carry modified_at (get the Postgres trigger).
MODIFIED_AT_TABLES = (
    "object_classes",
    "cameras",
    "model_versions",
    "counting_lines",
    "pipeline_runs",
    "tracks",
)

CLASSES = (
    (0, "person"),
    (1, "bicycle"),
    (2, "car"),
    (3, "motorcycle"),
    (4, "bus"),
    (5, "truck"),
)


def _tz() -> sa.DateTime:
    return sa.DateTime(timezone=True)


def _created_at() -> sa.Column:
    return sa.Column("created_at", _tz(), server_default=sa.func.now(), nullable=False)


def _modified_at() -> sa.Column:
    return sa.Column("modified_at", _tz(), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    is_pg = op.get_context().dialect.name == "postgresql"

    if is_pg:
        op.execute(
            """
            CREATE OR REPLACE FUNCTION set_modified_at() RETURNS trigger AS $$
            BEGIN
                NEW.modified_at = now();
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )

    # ---- object_classes -------------------------------------------------
    object_classes = op.create_table(
        "object_classes",
        sa.Column("class_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("class_name", sa.Text(), nullable=False),
        _created_at(),
        _modified_at(),
        sa.PrimaryKeyConstraint("class_id"),
        sa.UniqueConstraint("class_name", name="uq_object_classes_class_name"),
    )
    op.bulk_insert(
        object_classes,
        [{"class_id": cid, "class_name": cname} for cid, cname in CLASSES],
    )

    # ---- cameras --------------------------------------------------------
    op.create_table(
        "cameras",
        sa.Column("camera_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("location", sa.Text(), nullable=True),
        sa.Column("source_type", sa.Text(), nullable=False),
        sa.Column("rtsp_url", sa.Text(), nullable=True),
        sa.Column("resolution_width", sa.Integer(), nullable=True),
        sa.Column("resolution_height", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column("installed_at", _tz(), nullable=True),
        _created_at(),
        _modified_at(),
        sa.Column("deleted_at", _tz(), nullable=True),
        sa.PrimaryKeyConstraint("camera_id"),
        sa.CheckConstraint("source_type IN ('rtsp', 'file')", name="ck_cameras_source_type"),
        sa.CheckConstraint(
            "source_type <> 'rtsp' OR rtsp_url IS NOT NULL",
            name="ck_cameras_rtsp_url_required",
        ),
        sa.CheckConstraint(
            "rtsp_url IS NULL OR rtsp_url NOT LIKE '%://%@%'",
            name="ck_cameras_rtsp_url_no_credentials",
        ),
        sa.CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance')", name="ck_cameras_status"
        ),
        sa.CheckConstraint(
            "resolution_width IS NULL OR resolution_width > 0",
            name="ck_cameras_resolution_width_positive",
        ),
        sa.CheckConstraint(
            "resolution_height IS NULL OR resolution_height > 0",
            name="ck_cameras_resolution_height_positive",
        ),
    )
    op.create_index(
        "ux_cameras_name",
        "cameras",
        ["name"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
        sqlite_where=sa.text("deleted_at IS NULL"),
    )

    # ---- model_versions -------------------------------------------------
    op.create_table(
        "model_versions",
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("framework", sa.Text(), nullable=True),
        sa.Column("weights_path", sa.Text(), nullable=True),
        sa.Column("config", JSONType, nullable=True),
        _created_at(),
        _modified_at(),
        sa.PrimaryKeyConstraint("model_id"),
        sa.UniqueConstraint("name", "version", name="uq_model_versions_name_version"),
        sa.CheckConstraint("kind IN ('detector', 'tracker')", name="ck_model_versions_kind"),
        sa.CheckConstraint(
            "weights_path IS NULL OR "
            "(weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%')",
            name="ck_model_versions_weights_path_relative",
        ),
    )

    # ---- counting_lines -------------------------------------------------
    op.create_table(
        "counting_lines",
        sa.Column("line_id", sa.Integer(), nullable=False),
        sa.Column("camera_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("coordinates", JSONType, nullable=False),
        sa.Column("frame_width", sa.Integer(), nullable=False),
        sa.Column("frame_height", sa.Integer(), nullable=False),
        sa.Column("in_direction", sa.Text(), nullable=False),
        _created_at(),
        _modified_at(),
        sa.Column("deactivated_at", _tz(), nullable=True),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.camera_id"]),
        sa.PrimaryKeyConstraint("line_id"),
        sa.CheckConstraint(
            "in_direction IN ('positive', 'negative')",
            name="ck_counting_lines_in_direction",
        ),
        sa.CheckConstraint("frame_width > 0", name="ck_counting_lines_frame_width_positive"),
        sa.CheckConstraint("frame_height > 0", name="ck_counting_lines_frame_height_positive"),
    )
    op.create_index("ix_counting_lines_camera_id", "counting_lines", ["camera_id"])

    # ---- pipeline_runs --------------------------------------------------
    op.create_table(
        "pipeline_runs",
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("camera_id", sa.Integer(), nullable=False),
        sa.Column("detector_model_id", sa.Integer(), nullable=False),
        sa.Column("tracker_model_id", sa.Integer(), nullable=True),
        sa.Column("source_uri", sa.Text(), nullable=False),
        sa.Column("recorded_start_at", _tz(), nullable=False),
        sa.Column("params", JSONType, nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'running'"), nullable=False),
        sa.Column("started_at", _tz(), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", _tz(), nullable=True),
        _created_at(),
        _modified_at(),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.camera_id"]),
        sa.ForeignKeyConstraint(["detector_model_id"], ["model_versions.model_id"]),
        sa.ForeignKeyConstraint(["tracker_model_id"], ["model_versions.model_id"]),
        sa.PrimaryKeyConstraint("run_id"),
        sa.CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'stopped')",
            name="ck_pipeline_runs_status",
        ),
        sa.CheckConstraint(
            "source_uri NOT LIKE '/%' AND source_uri NOT LIKE '%:%'",
            name="ck_pipeline_runs_source_uri_relative",
        ),
    )
    op.create_index("ix_pipeline_runs_camera_id", "pipeline_runs", ["camera_id"])

    # ---- tracks ---------------------------------------------------------
    op.create_table(
        "tracks",
        sa.Column("track_id", BigIntPK, nullable=False),
        sa.Column("pipeline_run_id", sa.Integer(), nullable=False),
        sa.Column("tracker_track_id", sa.Integer(), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=False),
        sa.Column("first_seen_at", _tz(), nullable=False),
        sa.Column("last_seen_at", _tz(), nullable=True),
        sa.Column("first_frame_index", sa.Integer(), nullable=False),
        sa.Column("last_frame_index", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        _created_at(),
        _modified_at(),
        sa.ForeignKeyConstraint(["pipeline_run_id"], ["pipeline_runs.run_id"]),
        sa.ForeignKeyConstraint(["class_id"], ["object_classes.class_id"]),
        sa.PrimaryKeyConstraint("track_id"),
        sa.UniqueConstraint("pipeline_run_id", "tracker_track_id", name="uq_tracks_run_tracker"),
        sa.CheckConstraint("status IN ('active', 'closed')", name="ck_tracks_status"),
    )
    op.create_index("ix_tracks_class_id", "tracks", ["class_id"])

    # ---- detection_events (append-only) ---------------------------------
    op.create_table(
        "detection_events",
        sa.Column("event_id", BigIntPK, nullable=False),
        sa.Column("track_id", BigIntPK, nullable=False),
        sa.Column("line_id", sa.Integer(), nullable=False),
        sa.Column("direction", sa.Text(), nullable=False),
        sa.Column("event_timestamp", _tz(), nullable=False),
        sa.Column("frame_index", sa.Integer(), nullable=False),
        sa.Column("video_time_s", sa.REAL(), nullable=False),
        sa.Column("frame_ref", sa.Text(), nullable=True),
        sa.Column("confidence_score", sa.REAL(), nullable=True),
        _created_at(),
        sa.ForeignKeyConstraint(["track_id"], ["tracks.track_id"]),
        sa.ForeignKeyConstraint(["line_id"], ["counting_lines.line_id"]),
        sa.PrimaryKeyConstraint("event_id"),
        sa.UniqueConstraint("track_id", "line_id", name="uq_detection_events_track_line"),
        sa.CheckConstraint("direction IN ('IN', 'OUT')", name="ck_detection_events_direction"),
        sa.CheckConstraint(
            "confidence_score IS NULL OR confidence_score BETWEEN 0 AND 1",
            name="ck_detection_events_confidence_range",
        ),
        sa.CheckConstraint(
            "frame_ref IS NULL OR "
            "(frame_ref NOT LIKE '/%' AND frame_ref NOT LIKE '%:%')",
            name="ck_detection_events_frame_ref_relative",
        ),
    )
    op.create_index(
        "ix_detection_events_line_time", "detection_events", ["line_id", "event_timestamp"]
    )
    op.create_index("ix_detection_events_timestamp", "detection_events", ["event_timestamp"])

    # ---- modified_at triggers (PostgreSQL only; ORM onupdate covers SQLite) ----
    if is_pg:
        for table in MODIFIED_AT_TABLES:
            op.execute(
                f"CREATE TRIGGER trg_{table}_modified_at BEFORE UPDATE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION set_modified_at()"
            )


def downgrade() -> None:
    is_pg = op.get_context().dialect.name == "postgresql"

    # Dropping a table drops its triggers; the shared function is dropped last.
    op.drop_table("detection_events")
    op.drop_table("tracks")
    op.drop_table("pipeline_runs")
    op.drop_table("counting_lines")
    op.drop_table("model_versions")
    op.drop_table("cameras")
    op.drop_table("object_classes")

    if is_pg:
        op.execute("DROP FUNCTION IF EXISTS set_modified_at()")

