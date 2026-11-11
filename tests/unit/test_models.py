"""[REQ-CVA-08] Schema behaviour tests. SQLite in-memory by default; set TEST_DATABASE_URL
(e.g. postgresql+psycopg2://...) to run the same tests against PostgreSQL."""

import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from video_analytics.storage.models import (
    Base,
    Camera,
    CountingLine,
    DetectionEvent,
    ModelVersion,
    ObjectClass,
    PipelineRun,
    Track,
)

T0 = datetime(2022, 5, 17, 14, 0, tzinfo=timezone.utc)


@pytest.fixture()
def session():
    url = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all(
            [
                ObjectClass(class_id=i, class_name=n)
                for i, n in enumerate(
                    ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
                )
            ]
        )
        s.commit()
        yield s
    Base.metadata.drop_all(engine)


@pytest.fixture()
def run(session):
    cam = Camera(name="gate-a", source_type="file")
    det = ModelVersion(
        name="yolov8s",
        version="8.0",
        kind="detector",
        weights_path="models/weights/yolov8s.pt",
    )
    trk = ModelVersion(name="bytetrack", version="1", kind="tracker")
    session.add_all([cam, det, trk])
    session.flush()
    line = CountingLine(
        camera_id=cam.camera_id,
        name="gate line",
        coordinates=[{"x": 0, "y": 540}, {"x": 1920, "y": 540}],
        frame_width=1920,
        frame_height=1080,
        in_direction="positive",
    )
    r = PipelineRun(
        camera_id=cam.camera_id,
        detector_model_id=det.model_id,
        tracker_model_id=trk.model_id,
        source_uri="data/raw/video_records/a.mp4",
        recorded_start_at=T0,
    )
    session.add_all([line, r])
    session.commit()
    return r, line


def _track(session, run, tid=1, cls=0):
    t = Track(
        pipeline_run_id=run.run_id,
        tracker_track_id=tid,
        class_id=cls,
        first_seen_at=T0,
        first_frame_index=0,
    )
    session.add(t)
    session.commit()
    return t


def _event(track, line, **kw):
    return DetectionEvent(
        track_id=track.track_id,
        line_id=line.line_id,
        direction="IN",
        event_timestamp=T0 + timedelta(seconds=3),
        frame_index=90,
        video_time_s=3.0,
        **kw,
    )


def test_timestamps_filled_and_utc(session, run):
    """[REQ-CVA-08] Verify created_at and modified_at are timezone-aware UTC."""
    r, _ = run
    assert r.created_at.tzinfo is not None and r.modified_at.tzinfo is not None


def test_bigint_pk_autoincrements(session, run):
    """[REQ-CVA-08] Verify BigIntPK auto-increments on both SQLite and PostgreSQL."""
    r, _ = run
    t1, t2 = _track(session, r, 1), _track(session, r, 2)
    assert t1.track_id and t2.track_id and t1.track_id != t2.track_id


def test_count_once_per_track_and_line(session, run):
    """[REQ-CVA-07, REQ-CVA-08] Verify uq_detection_events_track_line prevents double counting."""
    r, line = run
    t = _track(session, r)
    session.add(_event(t, line))
    session.commit()
    session.add(_event(t, line))
    with pytest.raises(IntegrityError):
        session.commit()


def test_tracker_id_unique_within_run_only(session, run):
    """[REQ-CVA-08] Verify uq_tracks_run_tracker scopes ByteTrack IDs to pipeline_run_id."""
    r, _ = run
    _track(session, r, tid=7)
    session.add(
        Track(
            pipeline_run_id=r.run_id,
            tracker_track_id=7,
            class_id=0,
            first_seen_at=T0,
            first_frame_index=0,
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_soft_deleted_camera_name_can_be_reused(session):
    """[REQ-CVA-08] Verify partial unique index ux_cameras_name allows re-creating soft-deleted camera."""
    a = Camera(name="gate-a", source_type="file")
    session.add(a)
    session.commit()
    session.add(Camera(name="gate-a", source_type="file"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    a = session.scalars(select(Camera)).one()
    a.soft_delete()
    session.commit()
    session.add(Camera(name="gate-a", source_type="file"))
    session.commit()
    active = session.scalars(select(Camera).where(Camera.not_deleted())).all()
    assert len(active) == 1 and active[0].camera_id != a.camera_id


def test_rtsp_requires_url_and_rejects_credentials(session):
    """[REQ-CVA-08] Verify RTSP camera requires rtsp_url and rejects embedded user:pass@ credentials."""
    session.add(Camera(name="x", source_type="rtsp"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    with pytest.raises(ValueError):
        Camera(
            name="y",
            source_type="rtsp",
            rtsp_url="rtsp://admin:secret@10.0.0.5/stream",
        )
    ok = Camera(name="z", source_type="rtsp", rtsp_url="rtsp://10.0.0.5/stream")
    session.add(ok)
    session.commit()


def test_absolute_paths_rejected(session):
    """[REQ-CVA-08] Verify absolute POSIX/Windows paths are rejected in ORM and DB CHECK constraints."""
    with pytest.raises(ValueError):
        ModelVersion(name="m", version="1", kind="detector", weights_path="/abs/y.pt")
    session.add(ModelVersion(name="m", version="1", kind="detector"))
    session.commit()
    session.add(
        PipelineRun(
            camera_id=1,
            detector_model_id=1,
            source_uri="D:/videos/a.mp4",
            recorded_start_at=T0,
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_naive_datetime_rejected(session, run):
    """[REQ-CVA-08] Verify UTCDateTime rejects naive datetimes."""
    r, _ = run
    session.add(
        Track(
            pipeline_run_id=r.run_id,
            tracker_track_id=9,
            class_id=0,
            first_seen_at=datetime(2022, 5, 17, 14, 0),
            first_frame_index=0,
        )
    )
    with pytest.raises(Exception):
        session.commit()


def test_modified_at_changes_on_update(session, run):
    """[REQ-CVA-08] Verify TimestampMixin updates modified_at on row modification."""
    r, _ = run
    old = T0
    r.modified_at = old
    session.commit()
    r.status = "completed"
    session.commit()
    session.refresh(r)
    assert r.modified_at > old


def test_bad_enum_values_rejected(session, run):
    """[REQ-CVA-08] Verify DB CHECK constraints reject invalid direction enum values."""
    r, line = run
    t = _track(session, r)
    ev = _event(t, line)
    ev.direction = "SIDEWAYS"
    session.add(ev)
    with pytest.raises(IntegrityError):
        session.commit()

