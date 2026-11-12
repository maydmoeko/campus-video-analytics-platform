"""Unit tests for `SPEC-003` (`[REQ-CVA-18]`, `[REQ-CVA-19]`, `[REQ-CVA-21]`).

Verifies:
  * `[REQ-CVA-18]`: `ByteTrackerWrapper.from_camera_fps` dynamic buffer & low-FPS IoU scaling,
    `LatestFrameVideoSource` (`maxsize=1` drop-oldest ring buffer), and `VirtualLineCounter`
    `min_track_frames` reflection-ghost persistence guard.
  * `[REQ-CVA-19]`: `PhotometricPreconditioner` fast luminance-gated `LAB` `L`-channel CLAHE,
    active gate polygon `ROI` + aspect-ratio/area shadow & reflection filter, and `FP32`
    photometric training augmentation (`build_train_kwargs(..., profile="campus_lighting")`).
  * `[REQ-CVA-21]`: `GateEvaluationRunner` 4-Gate testing lifecycle (`T1` dataset hygiene,
    `T2` overall + stratified per-condition `day`/`low_light`/`shadow_reflection` detection,
    `T3` MOTA/IDF1 + simulated CCTV FPS stride stress test, `T4` directional counting validation).
"""

from __future__ import annotations

import json
import sys
import time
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
import train as train_cli  # noqa: E402
from video_analytics.capture import FramePacket, LatestFrameVideoSource  # noqa: E402
from video_analytics.common.config import (  # noqa: E402
    ConfigValidationError,
    CountingLineSpec,
    PromotionGateConfig,
)
from video_analytics.counting import VirtualLineCounter  # noqa: E402
from video_analytics.detection import (  # noqa: E402
    Detection,
    PhotometricPreconditioner,
    filter_detections_by_roi_and_geometry,
)
from video_analytics.evaluation import GateEvaluationRunner  # noqa: E402
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)
from video_analytics.tracking import ByteTrackerWrapper, TrackedObject  # noqa: E402


class _SlowConsumerFastProducer:
    """Synthetic 10-frame stream emitted rapidly to exercise `LatestFrameVideoSource`."""

    def __init__(self, n_frames: int = 10, fps: float = 25.0) -> None:
        self._n = n_frames
        self.fps = fps

    def __iter__(self):
        for idx in range(self._n):
            frame = np.full((120, 160, 3), idx * 10, dtype=np.uint8)
            yield FramePacket(
                frame_index=idx,
                video_time_s=idx / self.fps,
                frame=frame,
                width=160,
                height=120,
            )
            time.sleep(0.004)


class _ConditionAwareStubDetector:
    """Stub detector keyed by embedded pixel marker so Gate T2/T3/T4 run deterministically."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        marker = int(frame[0, 0, 0])
        if marker == 101:
            # Test frame 1 (day): 1 car + 1 person matching normalized GT boxes
            return [
                Detection(
                    (0.20 * w, 0.40 * h, 0.40 * w, 0.60 * h),
                    0.94,
                    2,
                    "car",
                ),
                Detection(
                    (0.60 * w, 0.45 * h, 0.70 * w, 0.65 * h),
                    0.91,
                    0,
                    "person",
                ),
            ]
        if marker == 102:
            # Test frame 2 (low_light): 1 motorcycle matching normalized GT box
            return [
                Detection(
                    (0.42 * w, 0.42 * h, 0.58 * w, 0.62 * h),
                    0.88,
                    3,
                    "motorcycle",
                )
            ]
        if marker == 103:
            # Test frame 3 (shadow_reflection hard-negative): cleanly suppresses reflection!
            return []
        if 200 <= marker <= 210:
            # Sequence frames for Gate T3 & Gate T4: car moving upward (IN), person moving downward (OUT)
            step = marker - 200  # 0..5
            car_yc = 470.0 - step * 25.0  # 470 -> 445 -> 420 -> 395 -> 370 -> 345 (crosses y=420 IN)
            per_yc = 370.0 + step * 25.0  # 370 -> 395 -> 420 -> 445 -> 470 -> 495 (crosses y=420 OUT)
            return [
                Detection(
                    (360.0, car_yc - 30.0, 440.0, car_yc + 30.0),
                    0.93,
                    2,
                    "car",
                ),
                Detection(
                    (720.0, per_yc - 35.0, 770.0, per_yc + 35.0),
                    0.90,
                    0,
                    "person",
                ),
            ]
        return []


def _make_track(
    track_id: int,
    cx: float,
    cy: float,
    *,
    frames_seen: int,
    class_id: int = 2,
    class_name: str = "car",
) -> TrackedObject:
    return TrackedObject(
        tracker_track_id=track_id,
        bbox_xyxy=(cx - 25.0, cy - 25.0, cx + 25.0, cy + 25.0),
        confidence=0.90,
        class_id=class_id,
        class_name=class_name,
        centroid=(cx, cy),
        frames_seen=frames_seen,
    )


class TestFPSPhotometricAndTestingGates:
    """`SPEC-003` unit test suite covering `[REQ-CVA-18]`, `[REQ-CVA-19]`, and `[REQ-CVA-21]`."""

    def test_req_cva_18_fps_adaptive_bytetrack_and_ghost_persistence_guard(self) -> None:
        """`[REQ-CVA-18]` Verify FPS-scaled ByteTrack buffer/IoU, LatestFrameVideoSource, and ghost guard."""
        # 1. FPS-scaled track_buffer & low-FPS displacement IoU relaxation
        trk_10fps = ByteTrackerWrapper.from_camera_fps(
            native_fps=10.0, lost_hold_seconds=1.2
        )
        trk_25fps = ByteTrackerWrapper.from_camera_fps(
            native_fps=25.0, lost_hold_seconds=1.2
        )
        assert trk_10fps.config.track_buffer == 12
        assert trk_25fps.config.track_buffer == 30
        assert trk_10fps.config.match_thresh > trk_25fps.config.match_thresh

        # Large inter-frame jump at 10 FPS (box width=100 shifts +74px -> IoU = 26/174 = 0.149)
        d0 = [Detection((100.0, 200.0, 200.0, 300.0), 0.92, 2, "car")]
        d1_jump = [Detection((174.0, 200.0, 274.0, 300.0), 0.91, 2, "car")]
        t0 = trk_10fps.update(d0, frame_index=0, video_time_s=0.0)
        t1 = trk_10fps.update(d1_jump, frame_index=1, video_time_s=0.10)
        assert len(t0) == 1 and len(t1) == 1
        assert t1[0].tracker_track_id == t0[0].tracker_track_id  # Preserved without ID switch!

        # 2. LatestFrameVideoSource drops stale frames when consumer is slower than live RTSP producer
        received_indices: list[int] = []
        with LatestFrameVideoSource(_SlowConsumerFastProducer(n_frames=10, fps=25.0)) as live_src:
            for pkt in live_src:
                received_indices.append(pkt.frame_index)
                time.sleep(0.022)
        assert len(received_indices) < 10  # Stale intermediate frames dropped!
        assert received_indices[-1] == 9  # Always converges to latest frame without lag!

        # 3. Persistence guard (`min_track_frames=3`) blocks 2-frame reflection ghosts but counts real tracks
        gate_line = CountingLineSpec(
            line_id=1,
            name="main_gate_line",
            frame_width=1280,
            frame_height=720,
            coordinates=((150, 420), (1130, 420)),
            in_direction="negative",
        )
        counter = VirtualLineCounter([gate_line], min_track_frames=3)

        # Track #77 is a 2-frame wet-road reflection flicker that crosses y=420 on frame 1 then vanishes
        assert (
            counter.update(
                [_make_track(77, 500.0, 450.0, frames_seen=1)],
                frame_index=0,
                video_time_s=0.0,
                frame_size=(1280, 720),
            )
            == []
        )
        assert (
            counter.update(
                [_make_track(77, 500.0, 390.0, frames_seen=2)],
                frame_index=1,
                video_time_s=0.04,
                frame_size=(1280, 720),
            )
            == []
        )

        # Track #88 is a real car born near the line: crosses on frame 1 (seen=2) and persists on frame 2 (seen=3)
        assert (
            counter.update(
                [_make_track(88, 600.0, 450.0, frames_seen=1)],
                frame_index=2,
                video_time_s=0.08,
                frame_size=(1280, 720),
            )
            == []
        )
        assert (
            counter.update(
                [_make_track(88, 600.0, 395.0, frames_seen=2)],
                frame_index=3,
                video_time_s=0.12,
                frame_size=(1280, 720),
            )
            == []
        )
        ev_confirmed = counter.update(
            [_make_track(88, 600.0, 365.0, frames_seen=3)],
            frame_index=4,
            video_time_s=0.16,
            frame_size=(1280, 720),
        )
        assert len(ev_confirmed) == 1
        assert ev_confirmed[0].tracker_track_id == 88
        assert ev_confirmed[0].direction == "IN"

    def test_req_cva_19_low_light_clahe_roi_shadow_filter_and_fp32_aug_profile(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-CVA-19]` Verify low-light LAB-CLAHE, active ROI + shadow/reflection filter, and FP32 aug."""
        precond = PhotometricPreconditioner(
            enable_low_light_clahe=True,
            clahe_luma_threshold=65.0,
            clahe_clip_limit=2.2,
        )

        # Dark night CCTV frame (mean luma ~ 22 < 65) with dim vehicle silhouette
        dark_bgr = np.full((360, 640, 3), 18, dtype=np.uint8)
        dark_bgr[120:240, 220:420] = (46, 50, 48)
        enhanced_dark, applied_dark = precond.apply_with_meta(dark_bgr)
        assert applied_dark is True
        assert enhanced_dark.shape == dark_bgr.shape and enhanced_dark.dtype == np.uint8
        assert float(enhanced_dark.std()) > float(dark_bgr.std())

        # Bright daylight CCTV frame (mean luma ~ 155 >= 65) bypasses CLAHE completely
        day_bgr = np.full((360, 640, 3), 155, dtype=np.uint8)
        out_day, applied_day = precond.apply_with_meta(day_bgr)
        assert applied_day is False
        assert np.array_equal(out_day, day_bgr)

        # ROI polygon + aspect-ratio / area filter suppresses glass reflections & ground shadows
        roi_poly = [(0.10, 0.20), (0.90, 0.20), (0.90, 0.95), (0.10, 0.95)]
        raw_dets = [
            Detection((300.0, 400.0, 420.0, 500.0), 0.91, 2, "car"),  # Valid gate car
            Detection((20.0, 40.0, 95.0, 120.0), 0.78, 0, "person"),  # Outside ROI (wall glass reflection)
            Detection((400.0, 520.0, 690.0, 540.0), 0.66, 2, "car"),  # Elongated shadow (290x20 -> AR=14.5)
            Detection((500.0, 500.0, 505.0, 505.0), 0.62, 1, "bicycle"),  # Tiny noise speckle (25 px^2)
        ]
        filtered = filter_detections_by_roi_and_geometry(
            raw_dets,
            frame_size=(1280, 720),
            roi_polygon_norm=roi_poly,
            min_box_area_px=64.0,
            max_aspect_ratio=6.0,
        )
        assert len(filtered) == 1
        assert filtered[0].class_name == "car"
        assert filtered[0].bbox_xyxy == (300.0, 400.0, 420.0, 500.0)

        # FP32 photometric training augmentation profile (`amp=False`, `half=False`)
        ds_dir = tmp_path / "data" / "datasets" / "campus6"
        ds_dir.mkdir(parents=True)
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        kwargs = train_cli.build_train_kwargs(
            scale="yolov8s",
            data_yaml="data/datasets/campus6/data.yaml",
            epochs=30,
            batch=8,
            profile="campus_lighting",
            repo_root=tmp_path,
        )
        assert kwargs["amp"] is False
        assert kwargs["half"] is False
        assert kwargs["hsv_v"] >= 0.40
        assert kwargs["hsv_s"] >= 0.50
        assert kwargs["erasing"] > 0.0
        assert kwargs["mosaic"] > 0.0

        with pytest.raises(ConfigValidationError, match="FP32"):
            train_cli.build_train_kwargs(
                scale="yolov8s",
                data_yaml="data/datasets/campus6/data.yaml",
                amp=True,
                repo_root=tmp_path,
            )

    def test_req_cva_21_four_gate_stratified_condition_and_counting_evaluation(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-CVA-21]` Verify Gates T1-T4 stratified lighting/shadow metrics and DB persistence."""
        # 1. Build isolated SQLite DB with Domain 0-3 schema + view
        db_file = tmp_path / "test_gate_eval.db"
        db_url = f"sqlite:///{db_file.as_posix()}"
        engine = build_engine(db_url)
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

        # 2. Build leakage-free synthetic Campus6 dataset with condition metadata & hard-negative shadow frame
        ds_dir = tmp_path / "data" / "datasets" / "campus6"
        img_dir = ds_dir / "images"
        lbl_dir = ds_dir / "labels"
        sp_dir = ds_dir / "splits"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        sp_dir.mkdir(parents=True)

        def _write_sample(
            stem: str, marker: int, boxes_yolo: list[str]
        ) -> str:
            canvas = np.full((360, 640, 3), 90, dtype=np.uint8)
            # Uniform 16x16 macroblock preserves exact luminance through JPEG 4:2:0 DCT
            canvas[0:16, 0:16] = (marker, marker, marker)
            # Unique spatial pattern per stem so dHash is distinct across splits
            offset = (marker * 17) % 240
            cv2.rectangle(canvas, (offset + 32, 40), (offset + 122, 180), (220, 180, 120), -1)
            img_p = img_dir / f"{stem}.jpg"
            cv2.imwrite(str(img_p), canvas)
            (lbl_dir / f"{stem}.txt").write_text(
                "\n".join(boxes_yolo) + ("\n" if boxes_yolo else ""),
                encoding="utf-8",
            )
            return f"data/datasets/campus6/images/{stem}.jpg"

        tr_rel = _write_sample(
            "gateA_20261110_sess1_day_f000001", 51, ["2 0.30 0.50 0.20 0.20"]
        )
        va_rel = _write_sample(
            "gateA_20261111_sess2_day_f000001", 61, ["0 0.65 0.55 0.10 0.20"]
        )
        te_day = _write_sample(
            "gateA_20261112_sess3_day_f000001",
            101,
            ["2 0.30 0.50 0.20 0.20", "0 0.65 0.55 0.10 0.20"],
        )
        te_low = _write_sample(
            "gateA_20261112_sess3_low_light_f000002",
            102,
            ["3 0.50 0.52 0.16 0.20"],
        )
        te_shd = _write_sample(
            "gateA_20261112_sess3_shadow_f000003",
            103,
            [],  # Hard-negative strong shadow/reflection frame!
        )

        (sp_dir / "train.txt").write_text(f"{tr_rel}\n", encoding="utf-8")
        (sp_dir / "val.txt").write_text(f"{va_rel}\n", encoding="utf-8")
        (sp_dir / "test.txt").write_text(
            f"{te_day}\n{te_low}\n{te_shd}\n", encoding="utf-8"
        )
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\ntest: splits/test.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        (ds_dir / "annotations_meta.json").write_text(
            json.dumps(
                {
                    "frames": {
                        "gateA_20261112_sess3_day_f000001.jpg": {
                            "condition": "day",
                            "is_hard_negative": False,
                        },
                        "gateA_20261112_sess3_low_light_f000002.jpg": {
                            "condition": "low_light",
                            "is_hard_negative": False,
                        },
                        "gateA_20261112_sess3_shadow_f000003.jpg": {
                            "condition": "shadow_reflection",
                            "is_hard_negative": True,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        # 3. Synthetic 6-frame counting clip (1 car IN, 1 person OUT across y=420)
        clip_dir = tmp_path / "data" / "raw" / "video_records" / "2026-11-12_eval"
        clip_dir.mkdir(parents=True)
        seq_frames: list[np.ndarray] = []
        seq_gt_tracks: list[list[tuple[int, int, tuple[float, float, float, float]]]] = []
        for step in range(6):
            frm = np.full((720, 1280, 3), 40, dtype=np.uint8)
            frm[0, 0] = (200 + step, 200 + step, 200 + step)
            seq_frames.append(frm)
            car_yc = 470.0 - step * 25.0
            per_yc = 370.0 + step * 25.0
            seq_gt_tracks.append(
                [
                    (1, 2, (360.0, car_yc - 30.0, 440.0, car_yc + 30.0)),
                    (2, 0, (720.0, per_yc - 35.0, 770.0, per_yc + 35.0)),
                ]
            )

        runner = GateEvaluationRunner(
            session_factory=factory,
            repo_root=tmp_path,
            promotion_thresholds=PromotionGateConfig(
                min_map50=0.70,
                min_counting_accuracy_pct=90.0,
                min_live_fps=5.0,
                require_passing_gate=True,
            ),
        )
        report = runner.run_all_gates(
            detector=_ConditionAwareStubDetector(),
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            camera_id=seeded.camera_id,
            sequence_frames=seq_frames,
            sequence_gt_tracks=seq_gt_tracks,
            expected_counts={(2, "IN"): 1, (0, "OUT"): 1},
            clip_ref="data/raw/video_records/2026-11-12_eval/eval_clip.mp4",
            native_fps=25.0,
        )

        assert report["gate_t1"]["passed"] is True
        assert report["gate_t1"]["session_split_overlaps"] == 0
        assert report["gate_t1"]["hard_negative_frames"] == 1

        assert report["gate_t2"]["passed"] is True
        assert report["gate_t2"]["overall"]["map_50"] >= 0.95
        assert "day" in report["gate_t2"]["by_condition"]
        assert "low_light" in report["gate_t2"]["by_condition"]
        assert "shadow_reflection" in report["gate_t2"]["by_condition"]
        assert (
            report["gate_t2"]["by_condition"]["shadow_reflection"]["false_positives"]
            == 0
        )

        assert report["gate_t3"]["passed"] is True
        assert report["gate_t3"]["mota"] >= 90.0
        assert report["gate_t3"]["idf1"] >= 90.0
        assert len(report["gate_t3"]["fps_stress"]) >= 2

        assert report["gate_t4"]["passed"] is True
        assert report["gate_t4"]["counting_accuracy_pct"] == pytest.approx(100.0)
        assert report["gate_t4"]["evaluation_run_id"] is not None
        assert report["overall_passed"] is True

        with session_scope(factory) as session:
            rows = (
                session.execute(
                    text("SELECT accuracy_pct FROM v_count_validations")
                )
                .scalars()
                .all()
            )
            assert len(rows) == 2
            assert all(float(acc) == pytest.approx(100.0) for acc in rows)

        engine.dispose()
