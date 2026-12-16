"""Failing-first (`Red -> Green`) tests for Milestone M4 (`[REQ-MLC-04]`, `[REQ-MLC-05]`)."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import select, text

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate as evaluate_cli  # noqa: E402
import train as train_cli  # noqa: E402
from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.common.config import ConfigValidationError  # noqa: E402
from video_analytics.dashboard.services import DashboardRuntime  # noqa: E402
from video_analytics.dataset.curation import freeze_dataset_version  # noqa: E402
from video_analytics.evaluation.thesis_export import (  # noqa: E402
    export_experiments_csv,
    export_experiments_latex,
    summarize_experiment_runs,
)
from video_analytics.storage.models import (  # noqa: E402
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    ModelVersion,
    TrainingJob,
    utcnow,
)
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)


def _setup_workspace(tmp_path: Path) -> tuple[Path, str, object, object]:
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    shutil.copytree(REPO_ROOT / "scripts", ws / "scripts")
    ds_dir = ws / "data" / "datasets" / "campus6"
    (ds_dir / "images").mkdir(parents=True)
    (ds_dir / "labels").mkdir(parents=True)
    (ds_dir / "splits").mkdir(parents=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    # Write 3 visually distinct human-reviewed frames across train/val/test and freeze real v2 manifest
    h, w = 96, 128
    img_tr = np.zeros((h, w, 3), dtype=np.uint8)
    img_tr[:, :, 0] = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    img_va = np.zeros((h, w, 3), dtype=np.uint8)
    img_va[:, :, 1] = np.tile(np.linspace(255, 0, h, dtype=np.uint8)[:, None], (1, w))
    yy, xx = np.mgrid[0:h, 0:w]
    cb = (((xx // 12) + (yy // 12)) % 2 * 220).astype(np.uint8)
    img_te = np.stack([cb, 220 - cb, cb], axis=-1)
    meta_frames: dict[str, dict[str, object]] = {}
    for sp_name, stem, arr in (
        ("train", "gateA_20261201_c01_f000001", img_tr),
        ("val", "gateA_20261202_c02_f000001", img_va),
        ("test", "gateA_20261203_c03_f000001", img_te),
    ):
        cv2.imwrite(str(ds_dir / "images" / f"{stem}.jpg"), arr)
        (ds_dir / "labels" / f"{stem}.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (ds_dir / "splits" / f"{sp_name}.txt").write_text(
            f"data/datasets/campus6/images/{stem}.jpg\n", encoding="utf-8"
        )
        meta_frames[f"{stem}.jpg"] = {"label_source": "human", "reviewed": True}
    (ds_dir / "annotations_meta.json").write_text(
        json.dumps({"frames": meta_frames}), encoding="utf-8"
    )
    manifest = freeze_dataset_version(ds_dir, repo_root=ws, max_hamming=4)
    (ds_dir / ".test_manifest_sha").write_text(manifest["manifest_sha256"], encoding="utf-8")

    db_file = tmp_path / "m4.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)
    return ws, db_url, engine, factory


class TestTrainingJobsAndExperiments:
    """`[REQ-MLC-04]` & `[REQ-MLC-05]` Isolated subprocess training, orphan recovery, & thesis export."""

    def test_req_mlc_04_subprocess_training_job_isolation_and_orphan_recovery(
        self, tmp_path: Path
    ) -> None:
        """Isolated `models/training/job_<id>/`, frozen dataset lock, non-overwrite weights, & orphan recovery."""
        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=ws / "configs" / "model.yaml",
                    tracking_config_path=ws / "configs" / "tracking.yaml",
                    counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)
                draft_ds = repo.create_dataset(
                    name="campus6",
                    version="v4-draft",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                )
                frozen_ds = repo.create_dataset(
                    name="campus6",
                    version="v4-frozen",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                    split_seed=42,
                )
                real_sha = (ws / "data" / "datasets" / "campus6" / ".test_manifest_sha").read_text(encoding="utf-8").strip()
                repo.freeze_dataset(frozen_ds.dataset_id, manifest_sha256=real_sha)
                draft_id = int(draft_ds.dataset_id)
                frozen_id = int(frozen_ds.dataset_id)
                base_det_id = int(seeded.detector_model_id)

            # 1. Draft dataset MUST be blocked by scripts/train.py
            with pytest.raises((ValueError, ConfigValidationError), match="frozen"):
                train_cli.main(
                    [
                        "--scale",
                        "yolov8s",
                        "--dataset-id",
                        str(draft_id),
                        "--epochs",
                        "3",
                        "--seed",
                        "42",
                        "--dry-run",
                        "--repo-root",
                        str(ws),
                        "--database-url",
                        db_url,
                    ]
                )

            # 2. Seed an orphaned stale running TrainingJob (dead PID) and initialize DashboardRuntime -> recovered!
            with session_scope(factory) as session:
                orphan = TrainingJob(
                    dataset_id=frozen_id,
                    base_model_id=base_det_id,
                    scale="n",
                    epochs=2,
                    imgsz=640,
                    batch=4,
                    seed=7,
                    rect=True,
                    amp=False,
                    half=False,
                    status="running",
                    pid=999999,
                    run_dir="models/training/job_999",
                    git_commit="deadbeef",
                    config_hash="0" * 64,
                    started_at=utcnow(),
                )
                session.add(orphan)
                session.flush()
                orphan_id = int(orphan.job_id)

            runtime = DashboardRuntime(
                engine=engine,
                session_factory=factory,
                database_url=db_url,
                repo_root=ws,
            )
            try:
                with session_scope(factory) as session:
                    recovered = session.get(TrainingJob, orphan_id)
                    assert recovered is not None
                    assert recovered.status == "failed"
                    assert recovered.finished_at is not None
                    assert "orphan" in (recovered.error_message or "").lower()

                # 3. Trigger isolated synchronous dry-run training job via DashboardRuntime subprocess runner
                acquired, info = runtime.trigger_training(
                    scale="yolov8s",
                    epochs=3,
                    imgsz=640,
                    batch=8,
                    seed=42,
                    rect=True,
                    dataset_id=frozen_id,
                    dry_run=True,
                    synchronous=True,
                )
                assert acquired is True
                assert info["status"] == "completed"
                job_id = int(info["job_id"])
                run_dir = ws / info["run_dir"]
                assert info["run_dir"] == f"models/training/job_{job_id}"
                assert (run_dir / "resolved_train_config.yaml").is_file()
                assert (run_dir / "results.csv").is_file()
                summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
                assert summary["amp"] is False and summary["half"] is False
                assert summary["rect"] is True
                assert summary["seed"] == 42

                curves = runtime.get_training_curves(job_id)
                assert len(curves["epochs"]) == 3
                assert len(curves["map50"]) == 3

                with session_scope(factory) as session:
                    job_row = session.get(TrainingJob, job_id)
                    assert job_row is not None
                    assert job_row.status == "completed"
                    assert job_row.results_csv_path == f"models/training/job_{job_id}/results.csv"

                    new_mv = session.scalar(
                        select(ModelVersion).where(ModelVersion.training_job_id == job_id)
                    )
                    assert new_mv is not None
                    assert new_mv.model_id != base_det_id
                    assert new_mv.status == "candidate"
                    assert new_mv.dataset_id == frozen_id
            finally:
                runtime.shutdown()
        finally:
            engine.dispose()

    def test_req_mlc_05_experiments_csv_and_latex_booktabs_export(
        self, tmp_path: Path
    ) -> None:
        """Record `E1–E4` with `p50/p95/p99` & size buckets and export CSV + `booktabs` LaTeX."""
        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=ws / "configs" / "model.yaml",
                    tracking_config_path=ws / "configs" / "tracking.yaml",
                    counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)
                ds = repo.create_dataset(
                    name="campus6",
                    version="v5-eval",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                )
                real_sha = (ws / "data" / "datasets" / "campus6" / ".test_manifest_sha").read_text(encoding="utf-8").strip()
                repo.freeze_dataset(ds.dataset_id, manifest_sha256=real_sha)
                det_id = int(seeded.detector_model_id)
                trk_id = int(seeded.tracker_model_id)
                ds_id = int(ds.dataset_id)

            rc = evaluate_cli.main(
                [
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                    "--experiment",
                    "E1",
                    "--detector-model-id",
                    str(det_id),
                    "--tracker-model-id",
                    str(trk_id),
                    "--dataset-yaml",
                    "data/datasets/campus6/data.yaml",
                    "--split-name",
                    "test",
                    "--precision",
                    "0.88",
                    "--recall",
                    "0.83",
                    "--f1",
                    "0.854",
                    "--map50",
                    "0.842",
                    "--map50-95",
                    "0.615",
                    "--ap-small",
                    "0.512",
                    "--ap-medium",
                    "0.790",
                    "--ap-large",
                    "0.921",
                    "--mota",
                    "78.5",
                    "--idf1",
                    "76.2",
                    "--id-switches",
                    "2",
                    "--gt-tracks",
                    "50",
                    "--fps",
                    "34.2",
                    "--latency-ms",
                    "29.2",
                    "--p50-ms",
                    "27.1",
                    "--p95-ms",
                    "31.8",
                    "--p99-ms",
                    "36.4",
                    "--config-hash",
                    "1234abcd" * 8,
                    "--count-check",
                    "car:IN:20:19",
                ]
            )
            assert rc == 0

            with session_scope(factory) as session:
                rows = summarize_experiment_runs(session, experiment_code="E1")
                assert len(rows) == 1
                row = rows[0]
                assert row["experiment_code"] == "E1"
                assert row["split_name"] == "test"
                assert row["ap_small"] == pytest.approx(0.512)
                assert row["latency_p95_ms"] == pytest.approx(31.8)
                assert row["counting_accuracy_pct"] == pytest.approx(95.0)

                csv_text = export_experiments_csv(rows)
                parsed = list(csv.DictReader(io.StringIO(csv_text)))
                assert len(parsed) == 1
                assert parsed[0]["experiment_code"] == "E1"
                assert float(parsed[0]["latency_p95_ms"]) == pytest.approx(31.8)
                assert parsed[0]["config_hash"].startswith("1234abcd")

                tex_text = export_experiments_latex(
                    rows, caption="GTX 1080 E1 Benchmark", label="tab:e1_bench"
                )
                assert r"\begin{table*}" in tex_text  # [REQ-018.1-03] wide IEEE summary table uses table*
                assert r"\toprule" in tex_text
                assert r"\midrule" in tex_text
                assert r"\bottomrule" in tex_text
                assert r"1234abcd" in tex_text
        finally:
            engine.dispose()

    def test_req_mlc_04_and_05_cli_job_inheritance_lock_and_hardware_dedup(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-MLC-04]`, `[REQ-MLC-05]` CLI `--job-id` inherits DB params, file lock blocks concurrent GPU runs, & full HardwareConfig dedup."""
        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=ws / "configs" / "model.yaml",
                    tracking_config_path=ws / "configs" / "tracking.yaml",
                    counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)
                frozen_ds = repo.create_dataset(
                    name="campus6",
                    version="v4-cli",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                )
                real_sha = (ws / "data" / "datasets" / "campus6" / ".test_manifest_sha").read_text(encoding="utf-8").strip()
                repo.freeze_dataset(frozen_ds.dataset_id, manifest_sha256=real_sha)
                job = repo.create_training_job(
                    dataset_id=int(frozen_ds.dataset_id),
                    base_model_id=int(seeded.detector_model_id),
                    scale="n",
                    epochs=2,
                    imgsz=960,
                    batch=4,
                    seed=99,
                    rect=False,
                    amp=False,
                    half=False,
                    status="running",
                    run_dir="models/training/job_1",
                    git_commit="abc1234",
                    config_hash="f" * 64,
                )
                job_id = int(job.job_id)

                # HardwareConfig dedup across 7 fields (os/cpu/cuda mismatch creates distinct row)
                hw1 = repo.get_or_create_hardware_config(gpu="GTX 1080", os="Linux", opencv_version="4.10")
                hw2 = repo.get_or_create_hardware_config(gpu="GTX 1080", os="Windows", opencv_version="4.10")
                assert hw1.config_id != hw2.config_id

            # Active PID lock file blocks overlapping GPU run
            lock_file = ws / "models" / "training" / ".gpu_train.lock"
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            lock_file.write_text(json.dumps({"pid": os.getpid(), "job_id": 777}), encoding="utf-8")
            with pytest.raises(RuntimeError, match="lock|active"):
                train_cli.main(
                    [
                        "--job-id",
                        str(job_id),
                        "--dry-run",
                        "--repo-root",
                        str(ws),
                        "--database-url",
                        db_url,
                    ]
                )

            # Stale dead-PID lock is recovered automatically & `--job-id` inherits scale/epochs/imgsz/seed/rect
            lock_file.write_text(json.dumps({"pid": 999999, "job_id": 776}), encoding="utf-8")
            rc = train_cli.main(
                [
                    "--job-id",
                    str(job_id),
                    "--dry-run",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc == 0
            assert not lock_file.exists()

            summary = json.loads(
                (ws / f"models/training/job_{job_id}/train_summary.json").read_text(encoding="utf-8")
            )
            assert summary["scale"] == "yolov8n"
            assert summary["epochs"] == 2
            assert summary["imgsz"] == 960
            assert summary["batch"] == 4
            assert summary["seed"] == 99
            assert summary["rect"] is False
        finally:
            engine.dispose()

