"""[REQ-CVA-08, REQ-CVA-07] Integration tests for storage session, AnalyticsRepository, and seed_db.

Runs against SQLite in-memory by default; set TEST_DATABASE_URL (e.g. postgresql+psycopg2://...)
to execute the identical test suite against PostgreSQL.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from seed_db import seed_seminar2_defaults
from video_analytics.storage.models import (
    Base,
    Camera,
    CountingLine,
    ModelVersion,
    ObjectClass,
    Track,
)
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    resolve_database_url,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Recorded video capture timestamp: 2022-05-17 16:57:24+06:30 -> 10:27:24 UTC
T0_UTC = datetime(2022, 5, 17, 10, 27, 24, tzinfo=timezone.utc)


@pytest.fixture()
def session_factory():
    url = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")
    engine = build_engine(url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    factory = build_session_factory(engine)
    yield factory
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_req_cva_08_session_scope_sqlite_fk_and_rollback(tmp_path: Path):
    """[REQ-CVA-08] Verify resolve_database_url, SQLite PRAGMA foreign_keys=ON, and clean rollback."""
    db_file = tmp_path / "nested" / "test_analytics.db"
    resolved = resolve_database_url(f"sqlite:///{db_file.as_posix()}")
    assert resolved == f"sqlite:///{db_file.as_posix()}"
    assert db_file.parent.exists()

    engine = build_engine(resolved)
    Base.metadata.create_all(engine)
    factory = build_session_factory(engine)

    # Foreign keys must be enforced on SQLite: referencing non-existent camera_id=999 fails
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            session.add(
                CountingLine(
                    camera_id=999,
                    name="orphan_line",
                    coordinates=[{"x": 0, "y": 100}, {"x": 640, "y": 100}],
                    frame_width=640,
                    frame_height=480,
                    in_direction="negative",
                )
            )

    # Unhandled exception inside session_scope rolls back uncommitted rows
    with pytest.raises(RuntimeError, match="abort"):
        with session_scope(factory) as session:
            session.add(Camera(name="rollback_cam", source_type="file"))
            raise RuntimeError("abort")

    with session_scope(factory) as session:
        cams = session.scalars(select(Camera)).all()
        assert cams == []

    engine.dispose()


def test_req_cva_08_seed_db_is_idempotent_and_loads_yaml_configs(session_factory):
    """[REQ-CVA-08] Verify seed_seminar2_defaults populates Seminar-2 rows from YAML configs idempotently."""
    with session_scope(session_factory) as session:
        first = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        assert first.camera_name == "gate_a_cam_01"
        assert first.detector_name == "yolov8s"
        assert first.tracker_name == "bytetrack"
        assert first.line_names == ("main_gate_line",)

    # Running a second time must not duplicate cameras, models, classes, or active counting lines
    with session_scope(session_factory) as session:
        second = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        assert second.camera_id == first.camera_id
        assert second.detector_model_id == first.detector_model_id
        assert second.tracker_model_id == first.tracker_model_id

        assert len(session.scalars(select(ObjectClass)).all()) == 6
        assert len(session.scalars(select(Camera)).all()) == 1
        assert len(session.scalars(select(ModelVersion)).all()) == 2
        lines = session.scalars(select(CountingLine)).all()
        assert len(lines) == 1
        assert lines[0].in_direction == "negative"
        assert lines[0].is_active is True

        det = session.get(ModelVersion, first.detector_model_id)
        assert det is not None and det.kind == "detector"
        assert det.config is not None and det.config["half"] is False


def test_req_cva_08_start_pipeline_run_enforces_detector_and_tracker_kinds(session_factory):
    """[REQ-CVA-08] Verify AnalyticsRepository.start_pipeline_run rejects mismatched model kinds."""
    with session_scope(session_factory) as session:
        seeded = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        repo = AnalyticsRepository(session)

        # Passing a tracker model_id as detector_model_id must raise ValueError
        with pytest.raises(ValueError, match="kind='detector'"):
            repo.start_pipeline_run(
                camera_id=seeded.camera_id,
                detector_model_id=seeded.tracker_model_id,
                tracker_model_id=seeded.tracker_model_id,
                source_uri="data/raw/video_records/2022-05-17_pm/clip01.mp4",
                recorded_start_at=T0_UTC,
            )

        # Passing a detector model_id as tracker_model_id must raise ValueError
        with pytest.raises(ValueError, match="kind='tracker'"):
            repo.start_pipeline_run(
                camera_id=seeded.camera_id,
                detector_model_id=seeded.detector_model_id,
                tracker_model_id=seeded.detector_model_id,
                source_uri="data/raw/video_records/2022-05-17_pm/clip01.mp4",
                recorded_start_at=T0_UTC,
            )

        # Valid detector + tracker succeeds and finishes cleanly
        run = repo.start_pipeline_run(
            camera_id=seeded.camera_id,
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            source_uri="data/raw/video_records/2022-05-17_pm/clip01.mp4",
            recorded_start_at=T0_UTC,
            params={"half": False, "imgsz": 640},
        )
        assert run.status == "running"
        finished = repo.finish_pipeline_run(run.run_id, status="completed")
        assert finished.status == "completed"
        assert finished.finished_at is not None


def test_req_cva_08_soft_deleted_camera_filtered_by_not_deleted(session_factory):
    """[REQ-CVA-08] Verify Camera.not_deleted() hides soft-deleted cameras while preserving FKs."""
    with session_scope(session_factory) as session:
        seeded = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        repo = AnalyticsRepository(session)
        lines = repo.list_active_counting_lines(seeded.camera_id)
        assert len(lines) == 1

        run = repo.start_pipeline_run(
            camera_id=seeded.camera_id,
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            source_uri="data/raw/video_records/2022-05-17_pm/clip01.mp4",
            recorded_start_at=T0_UTC,
        )
        trk = repo.upsert_track(
            pipeline_run_id=run.run_id,
            tracker_track_id=1,
            class_id=2,  # car
            seen_at=T0_UTC,
            frame_index=0,
        )
        repo.record_crossing_event(
            track_id=trk.track_id,
            line_id=lines[0].line_id,
            direction="IN",
            event_timestamp=T0_UTC + timedelta(seconds=2),
            frame_index=50,
            video_time_s=2.0,
            confidence_score=0.91,
        )

        # Soft-delete the camera
        cam = repo.get_active_camera(seeded.camera_id)
        assert cam is not None
        cam.soft_delete()
        session.flush()

        assert repo.get_active_camera(seeded.camera_id) is None
        assert repo.get_active_camera_by_name("gate_a_cam_01") is None
        assert repo.list_active_cameras() == []
        assert repo.list_active_counting_lines(seeded.camera_id) == []

        # Starting a new pipeline run on a soft-deleted camera must raise ValueError
        with pytest.raises(ValueError, match="not found or deleted"):
            repo.start_pipeline_run(
                camera_id=seeded.camera_id,
                detector_model_id=seeded.detector_model_id,
                tracker_model_id=seeded.tracker_model_id,
                source_uri="data/raw/video_records/2022-05-17_pm/clip02.mp4",
                recorded_start_at=T0_UTC,
            )

        # Default dashboard summaries exclude soft-deleted camera events, while include_deleted_cameras=True keeps audit visibility
        default_counts = repo.get_counts_by_class()
        assert default_counts["car"] == {"IN": 0, "OUT": 0}
        audit_counts = repo.get_counts_by_class(include_deleted_cameras=True)
        assert audit_counts["car"] == {"IN": 1, "OUT": 0}


def test_req_cva_08_track_lifecycle_idempotent_crossing_and_3nf_summaries(session_factory):
    """[REQ-CVA-07, REQ-CVA-08] Verify track upsert/close, idempotent single counting, and 3NF queries."""
    with session_scope(session_factory) as session:
        seeded = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        repo = AnalyticsRepository(session)
        line = repo.list_active_counting_lines(seeded.camera_id)[0]
        run = repo.start_pipeline_run(
            camera_id=seeded.camera_id,
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            source_uri="data/raw/video_records/2022-05-17_pm/clip01.mp4",
            recorded_start_at=T0_UTC,
        )

        # Track 10 starts as car (2), crosses IN at +10s, then closes with majority-vote class truck (5)
        t10 = repo.upsert_track(
            pipeline_run_id=run.run_id,
            tracker_track_id=10,
            class_id=2,
            seen_at=T0_UTC + timedelta(seconds=8),
            frame_index=200,
        )
        ev1 = repo.record_crossing_event(
            track_id=t10.track_id,
            line_id=line.line_id,
            direction="IN",
            event_timestamp=T0_UTC + timedelta(seconds=10),
            frame_index=250,
            video_time_s=10.0,
            confidence_score=0.88,
        )
        assert ev1 is not None

        # Duplicate / jitter crossing for same (track_id, line_id) returns None cleanly
        dup = repo.record_crossing_event(
            track_id=t10.track_id,
            line_id=line.line_id,
            direction="OUT",
            event_timestamp=T0_UTC + timedelta(seconds=10.2),
            frame_index=255,
            video_time_s=10.2,
            confidence_score=0.80,
        )
        assert dup is None

        # Close track 10 with finalized majority-vote class truck (5)
        closed_t10 = repo.close_track(
            t10.track_id,
            final_class_id=5,
            last_seen_at=T0_UTC + timedelta(seconds=12),
            last_frame_index=300,
        )
        assert closed_t10.status == "closed"
        assert closed_t10.class_id == 5

        # Track 11: person (0) crossing OUT in the next UTC hour (11:05 UTC)
        t11 = repo.upsert_track(
            pipeline_run_id=run.run_id,
            tracker_track_id=11,
            class_id=0,
            seen_at=T0_UTC + timedelta(minutes=38),
            frame_index=5700,
        )
        ev2 = repo.record_crossing_event(
            track_id=t11.track_id,
            line_id=line.line_id,
            direction="OUT",
            event_timestamp=T0_UTC + timedelta(minutes=38, seconds=4),
            frame_index=5710,
            video_time_s=2284.0,
            confidence_score=0.94,
        )
        assert ev2 is not None

        # 3NF class summary resolves class_id through Track (reflecting finalized truck=5 and person=0)
        by_class = repo.get_counts_by_class(camera_id=seeded.camera_id)
        assert set(by_class.keys()) == {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
        assert by_class["truck"] == {"IN": 1, "OUT": 0}
        assert by_class["person"] == {"IN": 0, "OUT": 1}
        assert by_class["car"] == {"IN": 0, "OUT": 0}

        # UTC hourly buckets cover 10:00 UTC (1 IN) and 11:00 UTC (1 OUT)
        hourly = repo.get_hourly_counts(camera_id=seeded.camera_id)
        assert hourly == [
            {
                "hour_utc": datetime(2022, 5, 17, 10, 0, tzinfo=timezone.utc),
                "IN": 1,
                "OUT": 0,
            },
            {
                "hour_utc": datetime(2022, 5, 17, 11, 0, tzinfo=timezone.utc),
                "IN": 0,
                "OUT": 1,
            },
        ]

        # Recent events feed returns newest first with 3NF joined attributes
        recent = repo.list_recent_events(limit=10, camera_id=seeded.camera_id)
        assert len(recent) == 2
        assert recent[0]["class_name"] == "person"
        assert recent[0]["direction"] == "OUT"
        assert recent[0]["tracker_track_id"] == 11
        assert recent[1]["class_name"] == "truck"
        assert recent[1]["direction"] == "IN"
        assert recent[1]["tracker_track_id"] == 10

