"""Failing-first (`Red -> Green`) DB & Alembic `0004` tests for `SPEC-010` (`[REQ-010-07]`, `[REQ-010-08]`)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
import cv2
import numpy as np
import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.exc import IntegrityError

from video_analytics.dashboard import create_app
from video_analytics.storage.models import (
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    DatasetSplit,
    TrainingJob,
)
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return cfg


class TestDatabaseOptimizationAndMigration0004:
    """Verify `[REQ-010-07]` SQL `GROUP BY`/`JOIN` & lock hygiene and `[REQ-010-08]` migration `0004`."""

    def test_req_010_08_migration_0004_upgrade_downgrade_and_tensor_core_amp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-010-08]` Alembic `0004` adds `allow_tensor_core_amp` & indexes, supports downgrade to `0003`, and gates `amp` cleanly."""
        db_file = tmp_path / "mig_0004.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        monkeypatch.setenv("DATABASE_URL", db_url)
        cfg = _alembic_cfg(db_url)

        command.upgrade(cfg, "head")
        engine = build_engine(db_url)
        try:
            insp = inspect(engine)
            tj_cols = {c["name"] for c in insp.get_columns("training_jobs")}
            assert "allow_tensor_core_amp" in tj_cols

            ds_idx = {ix["name"] for ix in insp.get_indexes("dataset_splits")}
            assert "ix_dataset_splits_dataset_type" in ds_idx

            factory = build_session_factory(engine)
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=REPO_ROOT / "configs" / "model.yaml",
                    tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                    counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)
                ds = repo.create_dataset(
                    name="campus6",
                    version="v-amp-test",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                )
                repo.freeze_dataset(ds.dataset_id, manifest_sha256="b" * 64)

                # 1. Pascal / default (allow_tensor_core_amp=False) MUST still reject amp=True
                with pytest.raises(ValueError, match="FP32"):
                    repo.create_training_job(
                        dataset_id=ds.dataset_id,
                        base_model_id=seeded.detector_model_id,
                        scale="n",
                        epochs=5,
                        imgsz=640,
                        batch=4,
                        seed=42,
                        amp=True,
                        allow_tensor_core_amp=False,
                        run_dir="models/training/pascal_reject",
                        git_commit="abc1234",
                        config_hash="1" * 64,
                    )

                # 2. Tensor-Core host (allow_tensor_core_amp=True) cleanly persists amp=True
                amp_job = repo.create_training_job(
                    dataset_id=ds.dataset_id,
                    base_model_id=seeded.detector_model_id,
                    scale="n",
                    epochs=5,
                    imgsz=640,
                    batch=8,
                    seed=42,
                    amp=True,
                    allow_tensor_core_amp=True,
                    run_dir="models/training/rtx_amp_ok",
                    git_commit="abc1234",
                    config_hash="2" * 64,
                )
                assert amp_job.amp is True
                assert amp_job.allow_tensor_core_amp is True

            # 3. Raw SQL insert with amp=True and default allow_tensor_core_amp=False still raises IntegrityError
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
                            run_dir="models/training/raw_bad_amp",
                            git_commit="abc1234",
                            config_hash="3" * 64,
                        )
                    )
        finally:
            engine.dispose()

        # Downgrade to 0003 and re-upgrade to head cleanly
        command.downgrade(cfg, "0003")
        eng_down = build_engine(db_url)
        try:
            cols_down = {c["name"] for c in inspect(eng_down).get_columns("training_jobs")}
            assert "allow_tensor_core_amp" not in cols_down
        finally:
            eng_down.dispose()

        command.upgrade(cfg, "head")

    def test_req_010_07_sql_group_by_joins_and_sqlite_wal(self, tmp_path: Path) -> None:
        """`[REQ-010-07]` SQLite enables WAL + busy_timeout, and `list_datasets` uses SQL `GROUP BY` instead of loading all `DatasetSplit` rows."""
        db_file = tmp_path / "perf_010.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        engine = build_engine(db_url)
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
            journal_mode = str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower()
            assert journal_mode == "wal"

        ws = tmp_path / "ws"
        (ws / "configs").mkdir(parents=True)
        for cfg_p in (REPO_ROOT / "configs").glob("*.yaml"):
            (ws / "configs" / cfg_p.name).write_bytes(cfg_p.read_bytes())
        ds_dir = ws / "data" / "datasets" / "campus6"
        for sub in ("images", "labels", "splits"):
            (ds_dir / sub).mkdir(parents=True)
        img_p = ds_dir / "images" / "gateA_s1_day_f000001.jpg"
        cv2.imwrite(str(img_p), np.full((64, 64, 3), 128, dtype=np.uint8))
        (ds_dir / "labels" / "gateA_s1_day_f000001.txt").write_text(
            "2 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
        (ds_dir / "splits" / "train.txt").write_text(
            "data/datasets/campus6/images/gateA_s1_day_f000001.jpg\n", encoding="utf-8"
        )
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )

        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            seed_seminar2_defaults(
                session,
                model_config_path=ws / "configs" / "model.yaml",
                tracking_config_path=ws / "configs" / "tracking.yaml",
                counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
            )
            repo = AnalyticsRepository(session)
            ds = repo.create_dataset(
                name="campus6",
                version="v-group-by",
                data_yaml_path="data/datasets/campus6/data.yaml",
            )
            for idx in range(5):
                session.add(
                    DatasetSplit(
                        dataset_id=ds.dataset_id,
                        session_id=None,
                        split_type="train",
                        image_path=f"data/datasets/campus6/images/img_{idx}.jpg",
                        label_path=f"data/datasets/campus6/labels/img_{idx}.txt",
                    )
                )
        engine.dispose()

        app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
        try:
            container = app.extensions["service_container"]
            executed_sql: list[str] = []

            def _record_sql(_conn, _cur, stmt, _params, _ctx, _many):
                executed_sql.append(stmt.upper())

            event.listen(container.engine, "before_cursor_execute", _record_sql)
            try:
                executed_sql.clear()
                datasets = container.datasets.list_datasets()
                assert len(datasets) == 1
                assert datasets[0]["split_counts"]["train"] == 5
                assert any("GROUP BY" in s and "DATASET_SPLITS" in s for s in executed_sql)
            finally:
                event.remove(container.engine, "before_cursor_execute", _record_sql)
        finally:
            app.extensions["service_container"].shutdown()

    def test_req_010_11_unmigrated_alembic_db_raises_clear_migration_guidance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-010-11]` Starting Flask against a DB at Alembic `0003` raises actionable `DatabaseMigrationRequiredError` instead of raw SQL `UndefinedColumn`."""
        from video_analytics.storage.session import DatabaseMigrationRequiredError

        db_file = tmp_path / "stale_0003.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        monkeypatch.setenv("DATABASE_URL", db_url)
        cfg = _alembic_cfg(db_url)
        command.upgrade(cfg, "0003")

        with pytest.raises(DatabaseMigrationRequiredError) as exc_info:
            create_app({"TESTING": True, "DATABASE_URL": db_url})

        msg = str(exc_info.value)
        assert "0003" in msg
        assert "0004" in msg
        assert "make migrate" in msg

