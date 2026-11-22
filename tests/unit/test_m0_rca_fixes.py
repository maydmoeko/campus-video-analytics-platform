"""Failing-first (`Red -> Green`) tests for Milestone M0 `/pb-rca` root-cause fixes (`[REQ-RCA-01]`..`[REQ-RCA-04]`)."""

from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.common.config import (  # noqa: E402
    ModelConfig,
    PromotionGateConfig,
    TrackerConfig,
)
from video_analytics.counting import VirtualLineCounter  # noqa: E402
from video_analytics.dashboard.services import DashboardRuntime  # noqa: E402
from video_analytics.dataset.annotator import AnnotationStudioService  # noqa: E402
from video_analytics.detection import Detection, PhotometricPreconditioner, YOLODetector  # noqa: E402
from video_analytics.evaluation import GateEvaluationRunner  # noqa: E402
from video_analytics.pipeline import PipelineOrchestrator  # noqa: E402
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL, EvaluationRun  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)
from video_analytics.tracking import ByteTrackerWrapper  # noqa: E402


def _make_mp4(path: Path, *, num_frames: int = 4, fps: float = 20.0, size: tuple[int, int] = (128, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frm = np.full((size[1], size[0], 3), 50 + i * 15, dtype=np.uint8)
            writer.write(frm)
    finally:
        writer.release()


class _ConfAwareDatasetDetector:
    """Stub detector accepting `conf_threshold` so Gate T2 proves conf=0.001 PR sweeps work."""

    def __init__(self, op_conf: float = 0.25) -> None:
        self.op_conf = op_conf
        self.seen_eval_confs: list[float | None] = []

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        self.seen_eval_confs.append(conf_threshold)
        eff_conf = self.op_conf if conf_threshold is None else float(conf_threshold)
        h, w = frame.shape[:2]
        # Second car at conf=0.12 (below default 0.25) should participate in conf=0.001 AP curve!
        candidates = [
            Detection((0.20 * w, 0.40 * h, 0.40 * w, 0.60 * h), 0.92, 2, "car"),
            Detection((0.60 * w, 0.40 * h, 0.72 * w, 0.60 * h), 0.12, 2, "car"),
        ]
        return [d for d in candidates if d.confidence >= eff_conf]


class _IDSwapSeqDetector:
    """Deterministic sequence detector matching GT boxes over 20 frames while ByteTrack gets disrupted mid-way."""

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        step = int(frame[0, 0, 0])
        # Inject 4-frame full occlusion gap (frames 8..11 > track_buffer=2) so tracker spawns new ID=2 on frame 12!
        if 8 <= step <= 11:
            return []
        cx = 200.0 + step * 18.0
        return [Detection((cx - 30.0, 300.0, cx + 30.0, 360.0), 0.90, 2, "car")]


class _RecordingDetector(YOLODetector):
    """Subclass whose detect() records `conf_threshold` passed by PipelineOrchestrator without loading weights."""

    def __init__(self, cfg: ModelConfig, *, repo_root: Path) -> None:
        super().__init__(cfg, repo_root=repo_root)
        self.recorded_confs: list[float | None] = []

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        self.recorded_confs.append(conf_threshold)
        return []


class TestM0RootCauseFixes:
    """Failing-first suite verifying `[REQ-RCA-01]`..`[REQ-RCA-04]`."""

    def test_req_rca_01_gate_runner_empty_fail_trajectory_idf1_and_conf_sweep(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-RCA-01]` Empty sequences fail, PR sweeps conf=0.001, trajectory IDF1 penalizes ID swaps."""
        db_file = tmp_path / "m0_gate.db"
        engine = build_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            seeded = seed_seminar2_defaults(
                session,
                model_config_path=REPO_ROOT / "configs" / "model.yaml",
                tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
            )

        # Build minimal clean dataset with 2 GT boxes of the same class (one high-conf match, one 0.12 match)
        ds_dir = tmp_path / "data" / "datasets" / "campus6"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "splits").mkdir(parents=True)

        img = np.full((360, 640, 3), 120, dtype=np.uint8)
        cv2.imwrite(str(ds_dir / "images" / "gateA_20261110_s1_day_f000001.jpg"), img)
        (ds_dir / "labels" / "gateA_20261110_s1_day_f000001.txt").write_text(
            "2 0.30 0.50 0.20 0.20\n2 0.66 0.50 0.12 0.20\n",
            encoding="utf-8",
        )
        (ds_dir / "splits" / "test.txt").write_text(
            "data/datasets/campus6/images/gateA_20261110_s1_day_f000001.jpg\n",
            encoding="utf-8",
        )
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\ntest: splits/test.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )

        # 1. Empty sequence MUST FAIL (never return passed=True / 100.0)
        runner = GateEvaluationRunner(
            session_factory=factory,
            repo_root=tmp_path,
            promotion_thresholds=PromotionGateConfig(
                min_map50=0.50,
                min_counting_accuracy_pct=85.0,
                min_live_fps=5.0,
                require_passing_gate=True,
            ),
        )
        det_sweep = _ConfAwareDatasetDetector(op_conf=0.25)
        empty_report = runner.run_all_gates(
            detector=det_sweep,
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            camera_id=seeded.camera_id,
            sequence_frames=[],
        )
        assert empty_report["overall_passed"] is False
        assert empty_report["gate_t3"]["passed"] is False
        assert empty_report["gate_t4"]["passed"] is False
        assert empty_report["gate_t3"]["mota"] != 100.0
        assert empty_report["gate_t4"]["counting_accuracy_pct"] != 100.0
        # Gate T2 must have requested conf_threshold <= 0.001 so the conf=0.12 car raises AP50 above 0.50!
        assert any(c is not None and c <= 0.01 for c in det_sweep.seen_eval_confs)
        assert empty_report["gate_t2"]["overall"]["map_50"] >= 0.95

        # 2. Trajectory IDF1 must catch track fragmentation (~16 matching frames split across 2 IDs -> IDF1 != 100!)
        seq_frames: list[np.ndarray] = []
        seq_gt: list[list[tuple[int, int, tuple[float, float, float, float]]]] = []
        for step in range(20):
            f = np.full((720, 1280, 3), 40, dtype=np.uint8)
            f[0, 0] = (step, step, step)
            seq_frames.append(f)
            cx = 200.0 + step * 18.0
            seq_gt.append([(1, 2, (cx - 30.0, 300.0, cx + 30.0, 360.0))])

        swap_report = runner.run_all_gates(
            detector=_IDSwapSeqDetector(),
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            camera_id=seeded.camera_id,
            sequence_frames=seq_frames,
            sequence_gt_tracks=seq_gt,
            expected_counts=None,
            native_fps=10.0,
            photometric=PhotometricPreconditioner(),
        )
        # Frames 0..7 paired to ID #1 (8 obs), frames 12..19 paired to ID #2 (8 obs) out of 20 GT & 16 Pred ->
        # Global max IDTP = 8, so IDF1 = 2*8 / (20 + 16) = 44.44% (< 65%), NEVER inflated to 88.89%!
        assert swap_report["gate_t3"]["idf1"] < 65.0
        assert swap_report["gate_t3"]["id_switches"] >= 1
        assert "latency_p50_ms" in swap_report["gate_t3"]
        assert "latency_p95_ms" in swap_report["gate_t3"]
        assert "latency_p99_ms" in swap_report["gate_t3"]
        assert swap_report["gate_t3"]["passed"] is False
        # Zero crossings occurred (expected_counts=None, stride1_counts empty) -> Gate T4 must NOT pass with 100.0!
        assert swap_report["gate_t4"]["passed"] is False

        with session_scope(factory) as session:
            ev = session.get(EvaluationRun, swap_report["evaluation_run_id"])
            assert ev is not None
            assert ev.split_name == "test"
            assert ev.latency_p50_ms is not None and ev.latency_p50_ms >= 0.0
            assert ev.latency_p95_ms is not None and ev.latency_p95_ms >= ev.latency_p50_ms
            assert ev.latency_p99_ms is not None and ev.latency_p99_ms >= ev.latency_p95_ms
            assert ev.size_bucket_metrics_json is not None
            assert ev.per_condition_metrics_json is not None and "day" in ev.per_condition_metrics_json
            assert ev.confusion_matrix_json is not None

        engine.dispose()

    def test_req_rca_02_bytetrack_kalman_hungarian_class_gate_and_stage2(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-RCA-02]` 8-state Kalman carries small objects across occlusion; car cannot steal person ID; Stage-2 gets 0.10."""
        cfg = TrackerConfig(
            tracker_type="bytetrack",
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            track_buffer=6,
            match_thresh=0.8,
            fuse_score=True,
        )
        tracker = ByteTrackerWrapper(cfg)

        # 1. Small distant object (20x24 = 480 px^2) moves smoothly dx=+14 px/frame for 3 frames
        for f_idx in range(3):
            x = 100.0 + f_idx * 14.0
            tracks = tracker.update(
                [Detection((x, 200.0, x + 20.0, 224.0), 0.88, 0, "person")],
                frame_index=f_idx,
                video_time_s=f_idx * 0.04,
            )
            assert len(tracks) == 1
        person_tid = tracks[0].tracker_track_id

        # 2 frames of complete blur/dropout (frames 3 & 4)
        tracker.update([], frame_index=3, video_time_s=0.12)
        tracker.update([], frame_index=4, video_time_s=0.16)

        # Frame 5 reappears near predicted position x=170 (zero overlap with last seen x=128 -> IoU=0.0!)
        # at Stage-2 blurry confidence 0.14: Kalman prediction + small-box distance fallback must keep same ID!
        t5 = tracker.update(
            [Detection((170.0, 200.0, 190.0, 224.0), 0.14, 0, "person")],
            frame_index=5,
            video_time_s=0.20,
        )
        assert len(t5) == 1
        assert t5[0].tracker_track_id == person_tid

        # 2. Class-compatibility barrier: overlapping `car` MUST NOT steal `person`'s track ID!
        tracker.reset()
        p0 = tracker.update(
            [Detection((300.0, 300.0, 360.0, 420.0), 0.90, 0, "person")],
            frame_index=0,
            video_time_s=0.0,
        )
        pid = p0[0].tracker_track_id
        # Next frame: person is occluded, a car overlaps heavily at (295, 305, 365, 425) -> must spawn NEW ID!
        c1 = tracker.update(
            [Detection((295.0, 305.0, 365.0, 425.0), 0.89, 2, "car")],
            frame_index=1,
            video_time_s=0.04,
        )
        assert len(c1) == 1
        assert c1[0].tracker_track_id != pid
        assert c1[0].class_id == 2

        # 3. Probed clip FPS (e.g. 33.33 FPS from 2022-05-17_pm) scales track_buffer proportionally
        trk_33 = ByteTrackerWrapper.from_camera_fps(native_fps=33.33, lost_hold_seconds=1.2)
        assert trk_33.config.track_buffer == 40

        # 4. PipelineOrchestrator passes min(model_cfg.conf_threshold, tracker.track_low_thresh)=0.10 to YOLODetector
        db_file = tmp_path / "m0_orch.db"
        engine = build_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(engine)
        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            seeded = seed_seminar2_defaults(
                session,
                model_config_path=REPO_ROOT / "configs" / "model.yaml",
                tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
            )
        mcfg = ModelConfig(
            scale="yolov8s",
            weights_path="models/weights/yolov8s.pt",
            imgsz=640,
            conf_threshold=0.25,
            iou_threshold=0.45,
            device="cpu",
            half=False,
            classes={0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"},
            coco_class_map={0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5},
        )
        rec_det = _RecordingDetector(mcfg, repo_root=tmp_path)
        orch = PipelineOrchestrator(
            session_factory=factory,
            camera_id=seeded.camera_id,
            detector_model_id=seeded.detector_model_id,
            detector=rec_det,
            tracker=ByteTrackerWrapper(cfg),
            encode_jpeg=False,
            repo_root=tmp_path,
        )
        from video_analytics.capture.video_source import FramePacket

        orch.start_run(source_uri="data/raw/sample.mp4")
        orch.process_frame(
            FramePacket(
                frame_index=0,
                video_time_s=0.0,
                frame=np.zeros((120, 160, 3), dtype=np.uint8),
                width=160,
                height=120,
            )
        )
        assert rec_det.recorded_confs == [pytest.approx(0.10)]
        engine.dispose()

    def test_req_rca_03_collision_free_stems_and_no_premature_blank_txt(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-RCA-03]` Same-hour VLC clips produce unique image names and never emit blank .txt files prematurely."""
        raw_dir = tmp_path / "data" / "raw" / "video_records" / "2022-05-17_pm"
        clip1 = "data/raw/video_records/2022-05-17_pm/vlc-record-2022-05-17-17h02m31s-rtsp___192.168.10.2_554_cam.mp4"
        clip2 = "data/raw/video_records/2022-05-17_pm/vlc-record-2022-05-17-17h05m37s-rtsp___192.168.10.2_554_cam.mp4"
        _make_mp4(tmp_path / clip1, num_frames=4, fps=20.0)
        _make_mp4(tmp_path / clip2, num_frames=4, fps=20.0)

        svc = AnnotationStudioService(repo_root=tmp_path)
        r1 = svc.extract_clip_batch(clip1, sample_fps=5.0, camera_prefix="gateA", condition="day")
        r2 = svc.extract_clip_batch(clip2, sample_fps=5.0, camera_prefix="gateA", condition="day")

        assert set(r1["extracted_images"]).isdisjoint(set(r2["extracted_images"]))
        img_files = list((tmp_path / "data" / "datasets" / "campus6" / "images").glob("*.jpg"))
        assert len(img_files) == len(r1["extracted_images"]) + len(r2["extracted_images"])
        # Zero premature blank .txt label files should exist on extraction!
        lbl_files = list((tmp_path / "data" / "datasets" / "campus6" / "labels").glob("*.txt"))
        assert lbl_files == []

    def test_req_rca_04_update_settings_preserves_promoted_model_and_hysteresis(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-RCA-04]` update_settings keeps custom weights_path/imgsz and VirtualLineCounter min_track_frames."""
        tmp_repo = tmp_path / "workspace"
        shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
        (tmp_repo / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", tmp_repo / "data" / "README.md")

        db_file = tmp_path / "m0_settings.db"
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

        runtime = DashboardRuntime(
            engine=engine,
            session_factory=factory,
            database_url=db_url,
            repo_root=tmp_repo,
        )
        try:
            # Simulate a promoted custom checkpoint + min_track_frames=4
            custom_cfg = replace(
                runtime.orchestrator.detector.config,  # type: ignore[attr-defined]
                scale="yolov8m",
                weights_path="models/training/job_7/best.pt",
                imgsz=960,
                half=False,
            )
            runtime.orchestrator.detector.config = custom_cfg  # type: ignore[attr-defined]
            runtime.orchestrator.counter = VirtualLineCounter(
                runtime.orchestrator.counter.lines,
                min_track_frames=4,
            )

            runtime.update_settings(
                {
                    "conf_threshold": 0.30,
                    "iou_threshold": 0.50,
                    "in_direction": "negative",
                }
            )
            after_cfg = runtime.orchestrator.detector.config  # type: ignore[attr-defined]
            assert after_cfg.scale == "yolov8m"
            assert after_cfg.weights_path == "models/training/job_7/best.pt"
            assert after_cfg.imgsz == 960
            assert after_cfg.conf_threshold == pytest.approx(0.30)
            assert runtime.orchestrator.counter.min_track_frames == 4
        finally:
            runtime.shutdown()
            engine.dispose()
