"""SPEC-018 Wave 1 TDD Unit Tests: Core Evaluation & Counting Integrity (`[REQ-018-01..04]`)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.detection.yolo_detector import Detection
from video_analytics.evaluation.gate_runner import GateEvaluationRunner, _compute_prf1
from video_analytics.pipeline.orchestrator import counting_line_row_to_spec
from video_analytics.storage.models import CountingLine, EvaluationRun, HardwareConfig, ModelVersion
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _CountingStubDetector:
    """Deterministic stub detector that tracks how many frames it saw."""

    def __init__(self, fixed_dets: list[Detection] | None = None) -> None:
        self.config = SimpleNamespace(conf_threshold=0.25)
        self.fixed_dets = list(fixed_dets or [])
        self.calls = 0

    def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
        self.calls += 1
        thr = self.config.conf_threshold if conf_threshold is None else float(conf_threshold)
        return [d for d in self.fixed_dets if d.confidence >= thr]


def _setup_mini_env(tmp_path: Path) -> tuple[Path, str, Any]:
    db_url = f"sqlite:///{(tmp_path / 'spec018.db').as_posix()}"
    engine = build_engine(db_url)
    ensure_sqlite_schema_and_views(engine)
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=REPO_ROOT)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for yf in (REPO_ROOT / "configs").glob("*.yaml"):
        (cfg_dir / yf.name).write_bytes(yf.read_bytes())

    ds_dir = tmp_path / "data" / "datasets" / "campus6"
    for sub in ("images", "labels", "splits"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    return tmp_path, db_url, (engine, factory)


def _write_synthetic_video(path: Path, *, num_frames: int = 95, fps: float = 25.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"
    try:
        for i in range(num_frames):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frame, (20 + (i % 60), 80), (60 + (i % 60), 140), (0, 200, 120), -1)
            writer.write(frame)
    finally:
        writer.release()


class TestSpec018EvalIntegrity:
    """Verify `[REQ-018-01]` through `[REQ-018-04]`."""

    def test_req_018_01_full_clip_streaming_no_60_frame_truncation(self, tmp_path: Path) -> None:
        ws, _db_url, (engine, factory) = _setup_mini_env(tmp_path)
        try:
            clip_rel = "data/raw/synth_95f.mp4"
            _write_synthetic_video(ws / clip_rel, num_frames=95, fps=25.0)

            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = session.scalars(select(ModelVersion).where(ModelVersion.kind == "detector")).first()
                assert det_m is not None
                cam = repo.get_first_active_camera()
                assert cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            det_full = _CountingStubDetector()
            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            report_full = runner.run_all_gates(
                detector=det_full,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                native_fps=25.0,
                max_frames=None,
            )
            # Stride 1 sees 95 frames + Stride 2 sees ceil(95/2)=48 frames = 143 total
            assert report_full["gate_t3"]["frames_evaluated"] == 95
            assert det_full.calls == 95 + 48

            det_capped = _CountingStubDetector()
            report_cap = runner.run_all_gates(
                detector=det_capped,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                native_fps=25.0,
                max_frames=25,
            )
            assert report_cap["gate_t3"]["frames_evaluated"] == 25
            assert det_capped.calls == 25 + 13
        finally:
            engine.dispose()

    def test_req_018_02_dynamic_hardware_attribution_and_purge_invalid_runs(
        self, tmp_path: Path
    ) -> None:
        from scripts.purge_invalid_eval_runs import (
            find_invalid_evaluation_runs,
            purge_invalid_evaluation_runs,
        )

        ws, _db_url, (engine, factory) = _setup_mini_env(tmp_path)
        try:
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = session.scalars(select(ModelVersion).where(ModelVersion.kind == "detector")).first()
                assert det_m is not None
                cam = repo.get_first_active_camera()
                assert cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            runner.run_all_gates(
                detector=_CountingStubDetector(),
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
            )

            expected_hw = detect_host_hardware()
            with session_scope(factory) as session:
                hw_rows = list(session.scalars(select(HardwareConfig)))
                assert len(hw_rows) == 1
                assert hw_rows[0].gpu == expected_hw.gpu_name
                if not expected_hw.has_cuda:
                    assert "GTX 1080" not in (hw_rows[0].gpu or "")
                assert hw_rows[0].cpu == expected_hw.cpu_name
                assert hw_rows[0].ram_gb == int(round(expected_hw.ram_installed_gb))

                # Seed bogus rows matching live DB pollution (Darwin + GTX 1080 and empty 1.0 matrix)
                repo = AnalyticsRepository(session)
                bogus_hw = repo.get_or_create_hardware_config(
                    gpu="NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104)",
                    os="Darwin 27.2.0",
                    opencv_version="5.0.0",
                )
                zero_cm = {"labels": [*EXPECTED_CAMPUS_CLASSES.values(), "background"], "matrix": [[0] * 7 for _ in range(7)]}
                bad_run = repo.record_evaluation_run(
                    experiment_code="E1",
                    detector_model_id=det_id,
                    clip_ref="eval/bogus_dummy.mp4",
                    config_id=bogus_hw.config_id,
                    map_50=1.0,
                    precision=1.0,
                    recall=1.0,
                    confusion_matrix_json=zero_cm,
                )
                good_hw = repo.get_or_create_hardware_config(
                    gpu="NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104)",
                    cpu="Intel Xeon",
                    ram_gb=32,
                    os="Linux 6.8.0",
                    cuda_version="12.4",
                    opencv_version="4.10.0",
                )
                good_cm = {"labels": [*EXPECTED_CAMPUS_CLASSES.values(), "background"], "matrix": [[10] + [0] * 6] + [[0] * 7 for _ in range(6)]}
                good_run = repo.record_evaluation_run(
                    experiment_code="E1",
                    detector_model_id=det_id,
                    clip_ref="eval/valid_run.mp4",
                    config_id=good_hw.config_id,
                    map_50=0.88,
                    precision=0.90,
                    recall=0.86,
                    confusion_matrix_json=good_cm,
                )
                bad_id = int(bad_run.run_id)
                good_id = int(good_run.run_id)

            with session_scope(factory) as session:
                candidates = find_invalid_evaluation_runs(session)
                cand_ids = {c["run_id"] for c in candidates}
                assert bad_id in cand_ids
                assert good_id not in cand_ids

            dry_res = purge_invalid_evaluation_runs(factory, apply=False)
            assert dry_res["deleted_runs"] == 0
            assert bad_id in dry_res["candidate_run_ids"]

            apply_res = purge_invalid_evaluation_runs(factory, apply=True)
            assert apply_res["deleted_runs"] >= 1
            with session_scope(factory) as session:
                remaining_ids = {int(r.run_id) for r in session.scalars(select(EvaluationRun))}
                assert bad_id not in remaining_ids
                assert good_id in remaining_ids
        finally:
            engine.dispose()

    def test_req_018_03_counting_line_fidelity_and_virtual_line_dedup(self) -> None:
        vl_path = REPO_ROOT / "src" / "video_analytics" / "counting" / "virtual_line.py"
        tree = ast.parse(vl_path.read_text(encoding="utf-8"))
        func_counts: dict[str, int] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                func_counts[node.name] = func_counts.get(node.name, 0) + 1
        assert func_counts.get("compute_contain_viewport", 0) == 1
        assert func_counts.get("map_canvas_point_to_video_coords", 0) == 1
        assert func_counts.get("map_video_coords_to_canvas_point", 0) == 1

        row = CountingLine(
            line_id=1,
            camera_id=1,
            name="main_gate_line",
            frame_width=1280,
            frame_height=720,
            coordinates=[{"x": 150, "y": 420}, {"x": 1130, "y": 420}],
            in_direction="negative",
        )
        spec_default = counting_line_row_to_spec(row, repo_root=REPO_ROOT)
        assert spec_default.anchor_mode == "bottom_center"
        assert spec_default.hysteresis_px == pytest.approx(12.0)
        assert spec_default.confirm_frames == 2

        spec_ablation = counting_line_row_to_spec(
            row,
            repo_root=REPO_ROOT,
            anchor_mode="centroid",
            hysteresis_px=0.0,
            confirm_frames=1,
        )
        assert spec_ablation.anchor_mode == "centroid"
        assert spec_ablation.hysteresis_px == pytest.approx(0.0)
        assert spec_ablation.confirm_frames == 1

    def test_req_018_04_honest_empty_gt_scoring_coco_size_ap_and_no_train_fallback(
        self, tmp_path: Path
    ) -> None:
        assert _compute_prf1(0, 0, 0) == (0.0, 0.0, 0.0)

        ws, _db_url, (engine, factory) = _setup_mini_env(tmp_path)
        try:
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = session.scalars(select(ModelVersion).where(ModelVersion.kind == "detector")).first()
                assert det_m is not None
                cam = repo.get_first_active_camera()
                assert cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            # Empty dataset: never inflate to 1.0
            empty_rep = runner.run_all_gates(
                detector=_CountingStubDetector(),
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
            )
            assert empty_rep["gate_t2"]["overall"]["map_50"] == 0.0
            assert empty_rep["gate_t2"]["overall"]["precision"] == 0.0
            assert empty_rep["gate_t2"]["passed"] is False
            assert empty_rep["gate_t2"]["empty_gt"] is True

            # Train-only split must be refused under thesis evaluation and tagged otherwise
            ds_dir = ws / "data" / "datasets" / "campus6"
            img_path = ds_dir / "images" / "frame_001.jpg"
            cv2.imwrite(str(img_path), np.zeros((400, 400, 3), dtype=np.uint8))
            # Small box: 24x24 (area=576 < 1024), Large box: 120x120 (area=14400 >= 9216)
            (ds_dir / "labels" / "frame_001.txt").write_text(
                "2 0.1000 0.1000 0.0600 0.0600\n"
                "2 0.6000 0.6000 0.3000 0.3000\n",
                encoding="utf-8",
            )
            (ds_dir / "splits" / "train.txt").write_text(
                "data/datasets/campus6/images/frame_001.jpg\n", encoding="utf-8"
            )
            # Direct helper check: thesis mode refuses train fallback
            with pytest.raises(ValueError, match="val or test"):
                runner._resolve_eval_split_entries(require_thesis_ready=True)
            sp_name, sp_rows = runner._resolve_eval_split_entries(require_thesis_ready=False)
            assert sp_name == "train_fallback"
            assert len(sp_rows) == 1

            # Put the image in val.txt and verify COCO 0.50:0.95 AP_S / AP_L averaging
            (ds_dir / "splits" / "val.txt").write_text(
                "data/datasets/campus6/images/frame_001.jpg\n", encoding="utf-8"
            )
            # GT small box = (28, 28, 52, 52), shifted pred = (33, 28, 57, 52) -> IoU = 19/29 ≈ 0.655
            # GT large box = (180, 180, 300, 300), shifted pred = (205, 180, 325, 300) -> IoU = 95/145 ≈ 0.655
            # At IoU=0.50 only, AP_S=1.0 & AP_L=1.0; over COCO 0.50:0.95 (10 thresholds), 4/10 match -> ~0.40!
            stub_det = _CountingStubDetector(
                [
                    Detection(class_id=2, class_name="car", confidence=0.95, bbox_xyxy=(33.0, 28.0, 57.0, 52.0)),
                    Detection(class_id=2, class_name="car", confidence=0.92, bbox_xyxy=(205.0, 180.0, 325.0, 300.0)),
                ]
            )
            coco_rep = runner.run_all_gates(
                detector=stub_det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
            )
            ap_s = coco_rep["gate_t2"]["overall"]["ap_small"]
            ap_l = coco_rep["gate_t2"]["overall"]["ap_large"]
            assert coco_rep["gate_t2"]["overall"]["map_50"] == pytest.approx(1.0, abs=0.01)
            assert ap_s is not None and 0.35 <= ap_s <= 0.45
            assert ap_l is not None and 0.35 <= ap_l <= 0.45

            # Check models_evaluation.html template never badges partial runs (missing Count%) as PASS
            tpl = (
                REPO_ROOT
                / "src"
                / "video_analytics"
                / "dashboard"
                / "templates"
                / "models"
                / "models_evaluation.html"
            ).read_text(encoding="utf-8")
            assert "counting_accuracy_pct is none or pass_cnt" not in tpl
            assert "PARTIAL" in tpl
        finally:
            engine.dispose()
