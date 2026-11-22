"""Failing-first (`Red -> Green`) tests for Milestone M2 (`[REQ-MLC-01]`, `[REQ-RCA-05]`)."""

from __future__ import annotations

import re
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.dashboard import create_app  # noqa: E402
from video_analytics.dashboard.auth import authenticate_credentials, ensure_user  # noqa: E402
from video_analytics.storage.models import (  # noqa: E402
    AnnotationTask,
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    Dataset,
    ModelVersion,
    TrainingJob,
    User,
    VideoClip,
    VideoSession,
    utcnow,
)
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

_CSRF_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')


def _alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return cfg


class TestMigration0003AndAuthLockout:
    """`[REQ-MLC-01]` & `[REQ-RCA-05]` Schema `0003`, Repository, and `429` Login Lockout."""

    def test_req_mlc_01_alembic_0003_upgrade_downgrade_upgrade_cycle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-MLC-01]` Upgrade `0001->0002->0003`, downgrade `0002`, and re-upgrade `head` cleanly."""
        db_file = tmp_path / "alembic_cycle.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        monkeypatch.setenv("DATABASE_URL", db_url)
        cfg = _alembic_cfg(db_url)

        command.upgrade(cfg, "head")
        engine = build_engine(db_url)
        try:
            insp = inspect(engine)
            tables = set(insp.get_table_names())
            assert {"video_clips", "annotation_tasks", "training_jobs"}.issubset(tables)

            def _cols(tbl: str) -> set[str]:
                return {c["name"] for c in insp.get_columns(tbl)}

            assert {"time_block", "condition_tag"}.issubset(_cols("video_sessions"))
            assert {
                "status",
                "parent_dataset_id",
                "manifest_sha256",
                "split_seed",
                "frozen_at",
            }.issubset(_cols("datasets"))
            assert {
                "clip_id",
                "annotation_task_id",
                "condition_tag",
                "label_sha256",
            }.issubset(_cols("dataset_splits"))
            assert {
                "training_job_id",
                "dataset_id",
                "parent_model_id",
                "weights_sha256",
                "status",
            }.issubset(_cols("model_versions"))
            assert {
                "split_name",
                "clip_id",
                "training_job_id",
                "eval_params_json",
                "size_bucket_metrics_json",
                "per_condition_metrics_json",
                "confusion_matrix_json",
                "latency_p50_ms",
                "latency_p95_ms",
                "latency_p99_ms",
                "config_hash",
            }.issubset(_cols("evaluation_runs"))
            assert {"session_id", "clip_id"}.issubset(_cols("pipeline_runs"))
            assert {
                "last_login_at",
                "failed_login_attempts",
                "locked_until",
            }.issubset(_cols("users"))

            # Verify PG trigger DDL coverage in migration 0003 source
            mig_0003 = REPO_ROOT / "migrations" / "versions" / "0003_ml_lifecycle_traceability.py"
            mig_text = mig_0003.read_text(encoding="utf-8")
            assert "set_modified_at()" in mig_text
            for tbl in ("video_clips", "annotation_tasks", "training_jobs"):
                assert tbl in mig_text
        finally:
            engine.dispose()

        # Downgrade back to 0002 must cleanly remove all 0003 tables & columns
        command.downgrade(cfg, "0002")
        engine_down = build_engine(db_url)
        try:
            insp_down = inspect(engine_down)
            tables_down = set(insp_down.get_table_names())
            assert "video_clips" not in tables_down
            assert "annotation_tasks" not in tables_down
            assert "training_jobs" not in tables_down
            user_cols_down = {c["name"] for c in insp_down.get_columns("users")}
            assert "locked_until" not in user_cols_down
        finally:
            engine_down.dispose()

        # Re-upgrade back to head must succeed idempotently
        command.upgrade(cfg, "head")
        engine_reup = build_engine(db_url)
        try:
            assert {"video_clips", "annotation_tasks", "training_jobs"}.issubset(
                set(inspect(engine_reup).get_table_names())
            )
        finally:
            engine_reup.dispose()

    def test_req_mlc_01_constraints_and_domain2_domain3_repository(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-MLC-01]` DB CHECK/partial indexes + Domain 2/3 repository methods enforce invariants."""
        db_file = tmp_path / "repo_m2.db"
        engine = build_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
        factory = build_session_factory(engine)

        try:
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=REPO_ROOT / "configs" / "model.yaml",
                    tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                    counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)

                vs = repo.register_video_session(
                    session_code="20261115_noon",
                    source_dir="data/raw/video_records/2026-11-15_noon",
                    start_time=utcnow(),
                    camera_id=seeded.camera_id,
                    fps=25.0,
                    resolution_width=1920,
                    resolution_height=1080,
                    time_block="noon",
                    condition_tag="day",
                )
                assert vs.time_block == "noon"

                vc = repo.register_video_clip(
                    session_id=vs.session_id,
                    file_path="data/raw/video_records/2026-11-15_noon/clip_01.mp4",
                    sha256="a" * 64,
                    fps=25.0,
                    duration_s=12.0,
                    width=1920,
                    height=1080,
                    frame_count=300,
                )
                assert vc.clip_id is not None

                ds = repo.create_dataset(
                    name="campus6",
                    version="v2.0-m2",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                    split_seed=42,
                )
                assert ds.status == "draft"

                # Test split MUST reject prelabel_model_id or prelabel_used_sahi
                with pytest.raises(ValueError, match="test"):
                    repo.create_annotation_task(
                        session_id=vs.session_id,
                        clip_id=vc.clip_id,
                        dataset_id=ds.dataset_id,
                        split_purpose="test",
                        prelabel_model_id=seeded.detector_model_id,
                    )

                train_task = repo.create_annotation_task(
                    session_id=vs.session_id,
                    clip_id=vc.clip_id,
                    dataset_id=ds.dataset_id,
                    split_purpose="train",
                    prelabel_model_id=seeded.detector_model_id,
                    prelabel_used_sahi=True,
                )
                repo.update_annotation_task_qa(
                    train_task.task_id,
                    status="verified",
                    frame_count=30,
                    labeled_frames=30,
                    box_count=85,
                    precision_prelabel=0.91,
                    recall_prelabel=0.86,
                    edit_rate_union=0.14,
                    fn_added_rate=0.14,
                    fp_deleted_rate=0.09,
                    iaa_f1_50=0.89,
                    iaa_cohen_kappa=0.87,
                )

                frozen = repo.freeze_dataset(ds.dataset_id, manifest_sha256="b" * 64)
                assert frozen.status == "frozen"
                assert frozen.manifest_sha256 == "b" * 64
                assert frozen.frozen_at is not None

                # Single active running training job enforced
                job1 = repo.create_training_job(
                    dataset_id=ds.dataset_id,
                    base_model_id=seeded.detector_model_id,
                    scale="s",
                    epochs=10,
                    imgsz=640,
                    batch=8,
                    seed=42,
                    run_dir="models/training/job_1",
                    git_commit="deadbeef",
                    config_hash="c" * 64,
                    status="running",
                )
                assert job1.amp is False and job1.half is False

                with pytest.raises((ValueError, IntegrityError)):
                    repo.create_training_job(
                        dataset_id=ds.dataset_id,
                        base_model_id=seeded.detector_model_id,
                        scale="m",
                        epochs=10,
                        imgsz=640,
                        batch=8,
                        seed=43,
                        run_dir="models/training/job_2",
                        git_commit="deadbeef",
                        config_hash="d" * 64,
                        status="running",
                    )

                hw1 = repo.get_or_create_hardware_config(
                    gpu="NVIDIA GeForce GTX 1080",
                    cpu="Intel Xeon",
                    ram_gb=32,
                    os="Windows 11",
                    cuda_version="12.1",
                    pytorch_version="2.4.0",
                    opencv_version="4.10.0",
                )
                hw2 = repo.get_or_create_hardware_config(
                    gpu="NVIDIA GeForce GTX 1080",
                    cpu="Intel Xeon",
                    ram_gb=32,
                    os="Windows 11",
                    cuda_version="12.1",
                    pytorch_version="2.4.0",
                    opencv_version="4.10.0",
                )
                assert hw1.config_id == hw2.config_id

                ev = repo.record_evaluation_run(
                    experiment_code="E1",
                    detector_model_id=seeded.detector_model_id,
                    dataset_id=ds.dataset_id,
                    config_id=hw1.config_id,
                    split_name="test",
                    map_50=0.82,
                    map_50_95=0.58,
                    latency_p50_ms=22.1,
                    latency_p95_ms=28.4,
                    latency_p99_ms=33.0,
                    config_hash="e" * 64,
                    size_bucket_metrics_json={"ap_small": 0.45, "ap_medium": 0.78, "ap_large": 0.91},
                )
                assert ev.latency_p95_ms == pytest.approx(28.4)
                assert len(repo.list_experiment_runs(experiment_code="E1")) == 1

            # Verify raw SQLAlchemy CHECK constraint rejects amp=True directly
            with pytest.raises(IntegrityError):
                with session_scope(factory) as s_bad:
                    s_bad.add(
                        TrainingJob(
                            dataset_id=1,
                            scale="n",
                            epochs=5,
                            imgsz=640,
                            batch=4,
                            seed=1,
                            rect=True,
                            amp=True,
                            half=False,
                            status="queued",
                            run_dir="models/training/bad_amp",
                            git_commit="abc123",
                            config_hash="f" * 64,
                        )
                    )

            # Verify raw DB CHECK constraint rejects test prelabeling directly
            with pytest.raises(IntegrityError):
                with session_scope(factory) as s_bad_t:
                    s_bad_t.add(
                        AnnotationTask(
                            session_id=1,
                            clip_id=1,
                            split_purpose="test",
                            status="prelabeled",
                            prelabel_model_id=1,
                            prelabel_used_sahi=False,
                        )
                    )
        finally:
            engine.dispose()

    def test_req_rca_05_user_last_login_and_http_429_lockout(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-RCA-05]` Persist `last_login_at` on valid auth & return HTTP `429` after repeated failures."""
        tmp_repo = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
        (tmp_repo / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", tmp_repo / "data" / "README.md")

        db_file = tmp_path / "m2_auth.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        engine = build_engine(db_url)
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            seed_seminar2_defaults(
                session,
                model_config_path=tmp_repo / "configs" / "model.yaml",
                tracking_config_path=tmp_repo / "configs" / "tracking.yaml",
                counting_lines_config_path=tmp_repo / "configs" / "counting_lines.yaml",
            )
            ensure_user(
                session,
                username="locktest_admin",
                email="locktest@ucsy.edu.mm",
                password_plaintext="CorrectPass!99",
                role_name="Admin",
            )

        app = create_app(
            {
                "TESTING": True,
                "DATABASE_URL": db_url,
                "REPO_ROOT": str(tmp_repo),
            }
        )
        try:
            client = app.test_client()
            login_get = client.get("/login")
            csrf = _CSRF_RE.search(login_get.get_data(as_text=True)).group(1)

            # 1. Valid login persists User.last_login_at cleanly in DB
            ok_resp = client.post(
                "/login",
                data={
                    "username": "locktest_admin",
                    "password": "CorrectPass!99",
                    "csrf_token": csrf,
                },
                follow_redirects=False,
            )
            assert ok_resp.status_code in {200, 302}
            with session_scope(factory) as session:
                u = session.scalar(
                    select(User).where(User.username == "locktest_admin")
                )
                assert u is not None
                assert u.last_login_at is not None
                assert u.failed_login_attempts == 0
                assert u.locked_until is None

            # Log out using fresh post-login CSRF token and send 5 consecutive bad passwords
            authed_csrf = _CSRF_RE.search(client.get("/").get_data(as_text=True)).group(1)
            out_resp = client.post("/logout", headers={"X-CSRF-Token": authed_csrf})
            assert out_resp.status_code == 302
            login_get2 = client.get("/login")
            csrf2 = _CSRF_RE.search(login_get2.get_data(as_text=True)).group(1)

            statuses: list[int] = []
            for _ in range(5):
                bad_r = client.post(
                    "/login",
                    data={
                        "username": "locktest_admin",
                        "password": "WrongPassword!",
                        "csrf_token": csrf2,
                    },
                    follow_redirects=False,
                )
                statuses.append(bad_r.status_code)

            # Even with VALID password while locked, /login must return HTTP 429 + Retry-After!
            locked_r = client.post(
                "/login",
                data={
                    "username": "locktest_admin",
                    "password": "CorrectPass!99",
                    "csrf_token": csrf2,
                },
                follow_redirects=False,
            )
            assert locked_r.status_code == 429 or 429 in statuses
            assert locked_r.status_code == 429
            assert "Retry-After" in locked_r.headers

            # Once lockout expires, valid password logs in and resets counters
            with session_scope(factory) as session:
                u = session.scalar(
                    select(User).where(User.username == "locktest_admin")
                )
                assert u.failed_login_attempts >= 5
                assert u.locked_until is not None
                u.locked_until = utcnow() - timedelta(seconds=5)

            unblock_r = client.post(
                "/login",
                data={
                    "username": "locktest_admin",
                    "password": "CorrectPass!99",
                    "csrf_token": csrf2,
                },
                follow_redirects=False,
            )
            assert unblock_r.status_code in {200, 302}
            with session_scope(factory) as session:
                u = session.scalar(
                    select(User).where(User.username == "locktest_admin")
                )
                assert u.failed_login_attempts == 0
                assert u.locked_until is None
        finally:
            app.extensions["dashboard_runtime"].shutdown()
            engine.dispose()
