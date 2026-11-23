"""[REQ-CVA-08] Schema behaviour tests. SQLite in-memory by default; set TEST_DATABASE_URL
(e.g. postgresql+psycopg2://...) to run the same tests against PostgreSQL."""

import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from video_analytics.storage.models import (
     COUNT_VALIDATIONS_VIEW_SQL,
    Annotator,
    Base,
    Camera,
    CountingLine,
    CountValidation,
    Dataset,
    DatasetSplit,
    DetectionEvent,
    EdgeDevice,
    EvaluationMetricByClass,
    EvaluationRun,
    HardwareConfig,
    ModelVersion,
    ObjectClass,
    PipelineRun,
    Role,
    Track,
    User,
    VideoSession,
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
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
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
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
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
    synthetic_creds = ":".join(("testuser", "testpass"))
    with pytest.raises(ValueError):
        Camera(
            name="y",
            source_type="rtsp",
            rtsp_url=f"rtsp://{synthetic_creds}@10.0.0.5/stream",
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


def test_req_cva_08_rbac_roles_and_case_insensitive_soft_delete_users(session):
    """[REQ-CVA-08] Verify Role check constraint and case-insensitive partial unique indexes on User."""
    session.add(Role(role_name="SuperRoot"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    admin_role = Role(role_name="Admin", description="Full system administrator")
    session.add(admin_role)
    session.flush()

    u1 = User(
        role_id=admin_role.role_id,
        username="MayDMoeKo",
        email="MayD@ucsy.edu.mm",
        password_hash="scrypt:32768:8:1$saltsalt$hashhash",
    )
    session.add(u1)
    session.commit()

    # Case-insensitive duplicate username must fail while active
    session.add(
        User(
            role_id=admin_role.role_id,
            username="maydmoeko",
            email="other@ucsy.edu.mm",
            password_hash="scrypt:32768:8:1$saltsalt$hashhash",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    # Soft-deleting u1 allows re-registering the same username and email
    u1_db = session.scalars(select(User)).one()
    u1_db.soft_delete()
    session.commit()

    u2 = User(
        role_id=admin_role.role_id,
        username="maydmoeko",
        email="mayd@ucsy.edu.mm",
        password_hash="scrypt:32768:8:1$saltsalt$hashhash2",
    )
    session.add(u2)
    session.commit()
    active_users = session.scalars(select(User).where(User.not_deleted())).all()
    assert len(active_users) == 1 and active_users[0].user_id == u2.user_id


def test_req_cva_08_edge_device_camera_fk_and_soft_delete_ip_reuse(session):
    """[REQ-CVA-08] Verify EdgeDevice links to Camera.edge_device_id and supports IP reuse after soft delete."""
    pi1 = EdgeDevice(device_type="Raspberry Pi 3 Model B+", ip_address="192.168.10.50")
    session.add(pi1)
    session.flush()

    cam = Camera(
        name="gate-a-relayed",
        source_type="rtsp",
        rtsp_url="rtsp://192.168.10.50:8554/gate_a",
        edge_device_id=pi1.edge_device_id,
    )
    session.add(cam)
    session.commit()
    assert cam.edge_device is not None and cam.edge_device.ip_address == "192.168.10.50"

    # Duplicate active IP fails, then succeeds after soft delete
    session.add(EdgeDevice(device_type="Raspberry Pi 3 Model B+", ip_address="192.168.10.50"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    pi1_db = session.get(EdgeDevice, pi1.edge_device_id)
    assert pi1_db is not None
    pi1_db.soft_delete()
    session.commit()

    pi2 = EdgeDevice(device_type="Raspberry Pi 4", ip_address="192.168.10.50")
    session.add(pi2)
    session.commit()
    assert pi2.edge_device_id != pi1.edge_device_id


def test_req_cva_08_dataset_splits_enforce_web_supplement_train_only(session):
    """[REQ-CVA-08] Verify VideoSession, Dataset, Annotator, and DatasetSplit web-supplement train-only check."""
    vs = VideoSession(
        session_code="2022-05-17_pm",
        source_dir="data/raw/video_records/2022-05-17_pm",
        start_time=T0,
        fps=25.0,
    )
    ds = Dataset(
        name="campus6",
        version="v1.0",
        data_yaml_path="data/datasets/campus6/data.yaml",
    )
    ann = Annotator(name="May D Moe Ko")
    session.add_all([vs, ds, ann])
    session.commit()

    # Web supplement image (session_id=None) is allowed in 'train'
    s_train = DatasetSplit(
        dataset_id=ds.dataset_id,
        session_id=None,
        split_type="train",
        image_path="data/datasets/campus6/images/web_bus_01.jpg",
        label_path="data/datasets/campus6/labels/web_bus_01.txt",
    )
    session.add(s_train)
    session.commit()

    # Web supplement image (session_id=None) MUST be rejected in 'val' or 'test'
    session.add(
        DatasetSplit(
            dataset_id=ds.dataset_id,
            session_id=None,
            split_type="test",
            image_path="data/datasets/campus6/images/web_bus_02.jpg",
            label_path="data/datasets/campus6/labels/web_bus_02.txt",
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_req_cva_08_evaluation_runs_and_clamped_count_validations_view(session):
    """[REQ-CVA-08] Verify Domain 3 evaluation tables and v_count_validations clamped accuracy_pct."""
    det = ModelVersion(
        name="yolov8s",
        version="8.1-fp32",
        kind="detector",
        weights_path="models/weights/yolov8s.pt",
    )
    hw = HardwareConfig(gpu="NVIDIA GeForce GTX 1080", ram_gb=16, os="Ubuntu 22.04")
    session.add_all([det, hw])
    session.commit()

    # Missing both dataset_id and clip_ref must fail ck_evaluation_runs_target
    session.add(
        EvaluationRun(
            experiment_code="E3",
            detector_model_id=det.model_id,
            config_id=hw.config_id,
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    det = session.scalars(select(ModelVersion)).one()
    hw = session.scalars(select(HardwareConfig)).one()
    ev_run = EvaluationRun(
        experiment_code="E3",
        clip_ref="data/raw/video_records/2022-05-17_pm/clip01.mp4",
        detector_model_id=det.model_id,
        config_id=hw.config_id,
        mota=81.2,
        idf1=78.5,
        id_switches=2,
        gt_tracks=60,
        id_switch_rate=3.33,
    )
    session.add(ev_run)
    session.flush()

    session.add_all(
        [
            EvaluationMetricByClass(
                run_id=ev_run.run_id,
                class_id=2,
                precision=0.92,
                recall=0.89,
                f1_score=0.905,
                map_50=0.94,
                map_50_95=0.71,
            ),
            # GT=10, System=9 -> accuracy_pct = 90.0%
            CountValidation(
                run_id=ev_run.run_id,
                class_id=2,
                direction="IN",
                manual_ground_truth_count=10,
                system_output_count=9,
            ),
            # GT=5, System=12 -> raw (1 - 7/5)*100 = -40% -> clamped to 0.0%
            CountValidation(
                run_id=ev_run.run_id,
                class_id=0,
                direction="OUT",
                manual_ground_truth_count=5,
                system_output_count=12,
            ),
        ]
    )
    session.commit()

    rows = session.execute(
        text(
            "SELECT class_id, direction, accuracy_pct "
            "FROM v_count_validations ORDER BY class_id ASC"
        )
    ).all()
    assert len(rows) == 2
    assert rows[0][0] == 0 and rows[0][1] == "OUT" and pytest.approx(rows[0][2]) == 0.0
    assert rows[1][0] == 2 and rows[1][1] == "IN" and pytest.approx(rows[1][2]) == 90.0

