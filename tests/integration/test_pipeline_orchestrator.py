"""[REQ-CVA-09] Integration tests for PipelineOrchestrator and Phase 3 CLI scripts.

Verifies:
  1. Singleton detector lifecycle (zero weight reloads per frame) + decode -> detect -> track -> count -> store.
  2. Write-on-crossing / track-closure persistence into PipelineRun, Track, and DetectionEvent (3NF).
  3. Thread-safe PipelineSnapshot with HUD-annotated MJPEG bytes (\\xff\\xd8...\\xff\\xd9).
  4. scripts/run_pipeline.py end-to-end offline MP4 execution.
  5. scripts/train.py --dry-run GTX 1080 FP32 guard (amp=False, half=False) and ModelVersion registration.
  6. scripts/evaluate.py E3 persistence into EvaluationRun, EvaluationMetricByClass, CountValidation, and v_count_validations.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import select, text

import evaluate as evaluate_cli
import run_pipeline as run_pipeline_cli
import train as train_cli
from seed_db import seed_seminar2_defaults
from video_analytics.capture.video_source import IterableFrameSource
from video_analytics.common.config import ConfigValidationError
from video_analytics.detection.yolo_detector import Detection
from video_analytics.pipeline import PipelineOrchestrator
from video_analytics.storage.models import (
    COUNT_VALIDATIONS_VIEW_SQL,
    Base,
    CountValidation,
    DetectionEvent,
    EvaluationMetricByClass,
    EvaluationRun,
    ModelVersion,
    PipelineRun,
    Track,
)
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDED_START_UTC = datetime(2022, 5, 17, 10, 27, 24, tzinfo=timezone.utc)


class _DeterministicGateDetector:
    """Singleton stub detector scripted across frames without touching GPU weights."""

    def __init__(self, scripted_detections: list[list[Detection]]) -> None:
        self._scripted = scripted_detections
        self.detect_calls = 0
        self._cursor = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        assert frame.ndim == 3 and frame.shape[2] == 3
        self.detect_calls += 1
        idx = min(self._cursor, len(self._scripted) - 1)
        self._cursor += 1
        return list(self._scripted[idx])


@pytest.fixture()
def sqlite_db(tmp_path: Path):
    """Isolated file-backed SQLite database shared across ORM sessions and CLI invocations."""
    db_file = tmp_path / "test_phase3_orchestrator.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)
    yield db_url, factory
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
    Base.metadata.drop_all(engine)
    engine.dispose()


class TestPipelineOrchestrator:
    """[REQ-CVA-09] End-to-end PipelineOrchestrator & Phase 3 CLI integration suite."""

    def test_req_cva_09_end_to_end_frame_processing(self, sqlite_db) -> None:
        """[REQ-CVA-09] Verify singleton detector calls, IN/OUT DB persistence, and MJPEG snapshot."""
        _db_url, session_factory = sqlite_db

        with session_scope(session_factory) as session:
            seeded = seed_seminar2_defaults(
                session,
                model_config_path=REPO_ROOT / "configs" / "model.yaml",
                tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
            )

        # Seeded main_gate_line on 1280x720 is A=(150,420) -> B=(1130,420) with in_direction='negative',
        # anchor_mode='bottom_center', hysteresis_px=12.0, confirm_frames=2:
        #   - Moving upward with bottom_center y2 > 432 -> y2 < 408 for 2 frames => 'IN'
        #   - Moving downward with bottom_center y2 < 408 -> y2 > 432 for 2 frames => 'OUT'
        # Also include a stationary truck far from the line (y2=240) to confirm non-crossing tracks
        # do not emit crossing events.
        scripted_detections: list[list[Detection]] = [
            # Frame 0 (t=0.00s): car below line (y2=490), person above line (y2=360), stationary truck (y2=240)
            [
                Detection((300.0, 410.0, 400.0, 490.0), 0.92, 2, "car"),
                Detection((700.0, 260.0, 760.0, 360.0), 0.88, 0, "person"),
                Detection((950.0, 160.0, 1070.0, 240.0), 0.85, 5, "truck"),
            ],
            # Frame 1 (t=0.04s): car still outside hysteresis (y2=460), person still above (y2=390)
            [
                Detection((300.0, 380.0, 400.0, 460.0), 0.94, 2, "car"),
                Detection((700.0, 290.0, 760.0, 390.0), 0.89, 0, "person"),
                Detection((950.0, 160.0, 1070.0, 240.0), 0.86, 5, "truck"),
            ],
            # Frame 2 (t=0.08s): car crosses above hysteresis (y2=400 < 408, confirm 1/2), person crosses below (y2=445 > 432, confirm 1/2)
            [
                Detection((300.0, 320.0, 400.0, 400.0), 0.95, 2, "car"),
                Detection((700.0, 345.0, 760.0, 445.0), 0.91, 0, "person"),
                Detection((950.0, 160.0, 1070.0, 240.0), 0.84, 5, "truck"),
            ],
            # Frame 3 (t=0.12s): car confirmed IN (y2=375 < 408, confirm 2/2), person confirmed OUT (y2=475 > 432, confirm 2/2)
            [
                Detection((300.0, 295.0, 400.0, 375.0), 0.93, 2, "car"),
                Detection((700.0, 375.0, 760.0, 475.0), 0.90, 0, "person"),
                Detection((950.0, 160.0, 1070.0, 240.0), 0.85, 5, "truck"),
            ],
            # Frame 4 (t=0.16s): car jitters back across y=420 (y2=460) -> MUST NOT double-count!
            [
                Detection((300.0, 380.0, 400.0, 460.0), 0.91, 2, "car"),
                Detection((700.0, 405.0, 760.0, 505.0), 0.87, 0, "person"),
                Detection((950.0, 160.0, 1070.0, 240.0), 0.85, 5, "truck"),
            ],
        ]

        frames = [
            np.full((720, 1280, 3), fill_value=24, dtype=np.uint8)
            for _ in range(len(scripted_detections))
        ]
        detector = _DeterministicGateDetector(scripted_detections)

        orchestrator = PipelineOrchestrator(
            session_factory=session_factory,
            camera_id=seeded.camera_id,
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            detector=detector,
            encode_jpeg=True,
        )

        source = IterableFrameSource(frames, fps=25.0)
        snapshot = orchestrator.run_source(
            source,
            source_uri="data/raw/video_records/2022-05-17_pm/synthetic_gate_a.mp4",
            recorded_start_at=RECORDED_START_UTC,
            params={"half": False, "imgsz": 640},
        )

        # 1. Singleton lifecycle: detect() invoked once per frame, zero reloads
        assert detector.detect_calls == len(frames)

        # 2. Thread-safe snapshot verification (HUD + MJPEG buffer)
        assert snapshot.status == "completed"
        assert snapshot.run_id is not None
        assert snapshot.frame_index == len(frames) - 1
        assert snapshot.fps > 0.0
        assert snapshot.inference_ms >= 0.0
        assert snapshot.total_in == 1
        assert snapshot.total_out == 1
        assert snapshot.active_inside == 0
        assert snapshot.counts_by_class["car"] == {"IN": 1, "OUT": 0}
        assert snapshot.counts_by_class["person"] == {"IN": 0, "OUT": 1}
        assert snapshot.counts_by_class["truck"] == {"IN": 0, "OUT": 0}
        assert len(snapshot.recent_events) == 2
        assert snapshot.latest_jpeg is not None
        assert snapshot.latest_jpeg[:2] == b"\xff\xd8"
        assert snapshot.latest_jpeg[-2:] == b"\xff\xd9"

        # 3. Relational 3NF persistence verification
        with session_scope(session_factory) as session:
            run_row = session.get(PipelineRun, snapshot.run_id)
            assert run_row is not None
            assert run_row.status == "completed"
            assert run_row.finished_at is not None
            assert run_row.source_uri == "data/raw/video_records/2022-05-17_pm/synthetic_gate_a.mp4"

            tracks = session.scalars(
                select(Track).where(Track.pipeline_run_id == snapshot.run_id)
            ).all()
            # Write-on-crossing: only the 2 crossing tracks (car & person) hit the DB,
            # and both are closed at end of run with majority-voted class_id!
            assert len(tracks) == 2
            assert {t.status for t in tracks} == {"closed"}
            assert {t.class_id for t in tracks} == {0, 2}

            events = session.scalars(
                select(DetectionEvent).order_by(DetectionEvent.event_id.asc())
            ).all()
            assert len(events) == 2
            expected_crossing_ts = RECORDED_START_UTC + timedelta(seconds=3 / 25.0)
            for ev in events:
                assert ev.frame_index == 3
                assert pytest.approx(ev.video_time_s, rel=1e-4) == 0.12
                assert ev.event_timestamp == expected_crossing_ts

            repo = AnalyticsRepository(session)
            db_counts = repo.get_counts_by_class(pipeline_run_id=snapshot.run_id)
            assert db_counts["car"] == {"IN": 1, "OUT": 0}
            assert db_counts["person"] == {"IN": 0, "OUT": 1}
            assert db_counts["truck"] == {"IN": 0, "OUT": 0}

    def test_req_cva_09_train_dry_run_fp32_and_evaluate_e3_persistence(
        self, sqlite_db
    ) -> None:
        """[REQ-CVA-09] Verify train.py FP32 guard (amp=False) and evaluate.py E3 benchmark persistence."""
        db_url, session_factory = sqlite_db

        with session_scope(session_factory) as session:
            seed_seminar2_defaults(
                session,
                model_config_path=REPO_ROOT / "configs" / "model.yaml",
                tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
            )

        # 1. GTX 1080 Pascal GP104 FP32 guard: requesting FP16 / AMP must raise ConfigValidationError
        with pytest.raises(ConfigValidationError, match="FP32"):
            train_cli.build_train_kwargs(
                scale="yolov8s",
                data_yaml="data/datasets/campus6/data.yaml",
                epochs=5,
                amp=True,
            )

        kwargs = train_cli.build_train_kwargs(
            scale="yolov8m",
            data_yaml="data/datasets/campus6/data.yaml",
            epochs=10,
            imgsz=640,
            batch=8,
            device="cuda:0",
        )
        assert kwargs["amp"] is False
        assert kwargs["imgsz"] == 640

        rc_train = train_cli.main(
            [
                "--scale",
                "yolov8m",
                "--version",
                "8.1-campus6-dryrun",
                "--epochs",
                "10",
                "--dry-run",
                "--database-url",
                db_url,
            ]
        )
        assert rc_train == 0

        with session_scope(session_factory) as session:
            m_row = session.scalar(
                select(ModelVersion).where(
                    ModelVersion.name == "yolov8m",
                    ModelVersion.version == "8.1-campus6-dryrun",
                )
            )
            assert m_row is not None
            assert m_row.kind == "detector"
            assert m_row.config is not None
            assert m_row.config["half"] is False
            assert m_row.config["amp"] is False

        # 2. Evaluate E3 counting & tracking metrics persistence + v_count_validations view
        rc_eval = evaluate_cli.main(
            [
                "--experiment",
                "E3",
                "--clip-ref",
                "data/raw/video_records/2022-05-17_pm/clip01.mp4",
                "--detector-name",
                "yolov8s",
                "--mota-fp",
                "3",
                "--mota-fn",
                "5",
                "--id-switches",
                "2",
                "--gt-tracks",
                "50",
                "--idtp",
                "45",
                "--idfp",
                "3",
                "--idfn",
                "5",
                "--fps",
                "24.5",
                "--latency-ms",
                "28.2",
                "--class-metric",
                "car:0.92:0.89:0.905:0.94:0.71",
                "--count-check",
                "car:IN:10:9",
                "--count-check",
                "person:OUT:20:19",
                "--database-url",
                db_url,
            ]
        )
        assert rc_eval == 0

        with session_scope(session_factory) as session:
            ev_run = session.scalars(select(EvaluationRun)).one()
            assert ev_run.experiment_code == "E3"
            # MOTA = (1 - (3 + 5 + 2)/50)*100 = 80.0%
            assert pytest.approx(ev_run.mota, rel=1e-3) == 80.0
            # IDSW rate = (2 / 50)*100 = 4.0%
            assert pytest.approx(ev_run.id_switch_rate, rel=1e-3) == 4.0
            assert pytest.approx(ev_run.avg_fps, rel=1e-3) == 24.5

            cls_metrics = session.scalars(select(EvaluationMetricByClass)).all()
            assert len(cls_metrics) == 1
            assert cls_metrics[0].class_id == 2
            assert pytest.approx(cls_metrics[0].map_50, rel=1e-3) == 0.94

            cnt_rows = session.scalars(select(CountValidation)).all()
            assert len(cnt_rows) == 2

            view_rows = session.execute(
                text(
                    "SELECT class_id, direction, accuracy_pct "
                    "FROM v_count_validations ORDER BY class_id ASC"
                )
            ).all()
            assert len(view_rows) == 2
            # person (0) OUT: 19 vs 20 -> 95.0%; car (2) IN: 9 vs 10 -> 90.0%
            assert view_rows[0][0] == 0 and pytest.approx(view_rows[0][2]) == 95.0
            assert view_rows[1][0] == 2 and pytest.approx(view_rows[1][2]) == 90.0

    def test_req_cva_09_run_pipeline_cli_writes_annotated_mp4_and_db_run(
        self, sqlite_db, tmp_path: Path
    ) -> None:
        """[REQ-CVA-09] Verify run_pipeline.py processes an MP4 clip with a pluggable detector and exports video."""
        db_url, session_factory = sqlite_db

        clip_path = tmp_path / "vlc-record-2022-05-17-16h57m24s-gate_a.mp4"
        out_path = tmp_path / "annotated_out.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, 25.0, (640, 360))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
        writer.release()

        stub = _DeterministicGateDetector([[], [], []])
        rc = run_pipeline_cli.main(
            [
                "--video",
                str(clip_path),
                "--output-video",
                str(out_path),
                "--seed",
                "--database-url",
                db_url,
            ],
            detector_override=stub,
        )
        assert rc == 0
        assert stub.detect_calls == 3
        assert out_path.is_file() and out_path.stat().st_size > 0

        with session_scope(session_factory) as session:
            runs = session.scalars(select(PipelineRun)).all()
            assert len(runs) == 1
            assert runs[0].status == "completed"
            assert not runs[0].source_uri.startswith("/")
            assert ":" not in runs[0].source_uri

