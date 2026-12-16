"""SPEC-018.1 Wave 2 TDD Tests: Runner Hardening, Counting Rigor, E4 Telemetry & Synthetic LAB-CLAHE (`[REQ-018.1-04..06]`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from video_analytics.common.config import PromotionGateConfig
from video_analytics.detection.photometric import PhotometricPreconditioner
from video_analytics.detection.yolo_detector import Detection
from video_analytics.evaluation import runner as eval_runner
from video_analytics.evaluation.gate_runner import GateEvaluationRunner
from video_analytics.evaluation.thesis_export import summarize_experiment_runs
from video_analytics.storage.models import EvaluationRun, ModelVersion
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_workspace(tmp_path: Path) -> tuple[Path, str, Any, Any]:
    db_url = f"sqlite:///{(tmp_path / 'spec018_1_w2.db').as_posix()}"
    engine = build_engine(db_url)
    ensure_sqlite_schema_and_views(engine)
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=REPO_ROOT)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for yf in (REPO_ROOT / "configs").glob("*.yaml"):
        (cfg_dir / yf.name).write_bytes(yf.read_bytes())

    for exp_yaml in (REPO_ROOT / "experiments").glob("*/config.yaml"):
        dst_exp = tmp_path / "experiments" / exp_yaml.parent.name / "config.yaml"
        dst_exp.parent.mkdir(parents=True, exist_ok=True)
        dst_exp.write_bytes(exp_yaml.read_bytes())

    ds_dir = tmp_path / "data" / "datasets" / "campus6"
    for sub in ("images", "labels", "splits"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    return tmp_path, db_url, engine, factory


def _write_bright_clip(path: Path, *, num_frames: int = 10, luma: int = 122) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frm = np.full((240, 320, 3), luma, dtype=np.uint8)
            cv2.rectangle(frm, (40 + i * 8, 90), (90 + i * 8, 150), (min(255, luma + 40), luma, luma), -1)
            writer.write(frm)
    finally:
        writer.release()


class TestSpec0181Wave2RunnerAndTelemetry:
    """Verify `[REQ-018.1-04]`, `[REQ-018.1-05]`, and `[REQ-018.1-06]`."""

    def test_req_018_1_04_dataset_yaml_honored_dry_run_excluded_variants_and_multiclip_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-018.1-04]` Honor --dataset-yaml, exclude stale dry_run/missing weights, support COCO vs finetuned, multi-clip, and fail-fast GT guards."""
        from scripts.run_icca_experiments import build_experiment_plan, main as matrix_main

        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            # 1. Create a SEPARATE custom dataset (campus6_custom) while leaving default campus6 empty!
            custom_ds = ws / "data" / "datasets" / "campus6_custom"
            for sub in ("images", "labels", "splits"):
                (custom_ds / sub).mkdir(parents=True, exist_ok=True)
            (custom_ds / "data.yaml").write_text(
                "path: data/datasets/campus6_custom\ntrain: splits/train.txt\nval: splits/val.txt\n"
                "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
                encoding="utf-8",
            )
            cv2.imwrite(
                str(custom_ds / "images" / "custom_001.jpg"),
                np.full((400, 400, 3), 120, dtype=np.uint8),
            )
            (custom_ds / "labels" / "custom_001.txt").write_text(
                "2 0.5000 0.5000 0.2500 0.2500\n", encoding="utf-8"
            )
            (custom_ds / "splits" / "test.txt").write_text(
                "data/datasets/campus6_custom/images/custom_001.jpg\n", encoding="utf-8"
            )

            # 2. Seed a stale dry_run=True yolov8s row AND a missing-weights candidate row after pretrained yolov8s
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                pretrained_s = repo.find_latest_detector_by_name("yolov8s")
                assert pretrained_s is not None
                pretrained_s_id = int(pretrained_s.model_id)

                stale_dry = repo.upsert_trained_model_version(
                    scale="yolov8s",
                    version="v-dryrun-stale",
                    weights_path="models/weights/yolov8s_campus6_missing.pt",
                    train_meta={"dry_run": True, "half": False, "amp": False},
                    create_new_version=True,
                )
                stale_missing = repo.upsert_trained_model_version(
                    scale="yolov8s",
                    version="v-missing-file",
                    weights_path="models/weights/does_not_exist.pt",
                    train_meta={"dry_run": False, "half": False, "amp": False},
                    create_new_version=True,
                )
                assert int(stale_dry.model_id) > pretrained_s_id
                assert int(stale_missing.model_id) > int(stale_dry.model_id)

                # Also create a real existing fine-tuned weights file for yolov8s
                ft_weights_rel = "models/weights/yolov8s_finetuned_real.pt"
                (ws / ft_weights_rel).parent.mkdir(parents=True, exist_ok=True)
                (ws / ft_weights_rel).write_bytes(b"stub-pt-bytes")
                real_ft = repo.upsert_trained_model_version(
                    scale="yolov8s",
                    version="v1-real-ft",
                    weights_path=ft_weights_rel,
                    train_meta={"dry_run": False, "half": False, "amp": False},
                    create_new_version=True,
                )
                real_ft.status = "candidate"
                session.flush()
                real_ft_id = int(real_ft.model_id)

                # Add another dry_run row AFTER real_ft so naive model_id DESC would break!
                repo.upsert_trained_model_version(
                    scale="yolov8s",
                    version="v2-newer-dryrun",
                    weights_path="models/weights/newer_dryrun_missing.pt",
                    train_meta={"dry_run": True, "half": False, "amp": False},
                    create_new_version=True,
                )

                # Repository default filtered selection must skip dry_run and missing files
                chosen_auto = repo.find_latest_detector_by_name(
                    "yolov8s", exclude_dry_run=True, repo_root=ws
                )
                assert chosen_auto is not None and int(chosen_auto.model_id) == real_ft_id

                chosen_pre = repo.find_latest_detector_by_name(
                    "yolov8s",
                    exclude_dry_run=True,
                    repo_root=ws,
                    weight_variant="pretrained",
                )
                assert chosen_pre is not None and int(chosen_pre.model_id) == pretrained_s_id

            # 3. CLI --auto-eval MUST honor --dataset-yaml AND select valid model (skipping newer dry_run)
            seen_weights: list[str] = []

            class _FakeCarYolo:
                def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
                    self.config = config
                    seen_weights.append(str(config.weights_path))

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    return [
                        Detection(
                            class_id=2,
                            class_name="car",
                            confidence=0.95,
                            bbox_xyxy=(150.0, 150.0, 250.0, 250.0),
                        )
                    ]

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakeCarYolo)

            rc_ft = eval_runner.main(
                [
                    "--experiment",
                    "E1",
                    "--auto-eval",
                    "--detector-name",
                    "yolov8s",
                    "--weight-variant",
                    "finetuned",
                    "--dataset-yaml",
                    "data/datasets/campus6_custom/data.yaml",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc_ft == 0
            assert seen_weights[-1] == ft_weights_rel

            # Auto-register missing yolov8n COCO-pretrained model cleanly on DB lacking yolov8n
            rc_n = eval_runner.main(
                [
                    "--experiment",
                    "E1",
                    "--auto-eval",
                    "--detector-name",
                    "yolov8n",
                    "--weight-variant",
                    "pretrained",
                    "--register-pretrained",
                    "--dataset-yaml",
                    "data/datasets/campus6_custom/data.yaml",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc_n == 0
            assert seen_weights[-1] == "models/weights/yolov8n.pt"

            with session_scope(factory) as session:
                runs = list(
                    session.scalars(select(EvaluationRun).order_by(EvaluationRun.run_id.asc()))
                )
                assert len(runs) == 2
                # Both evaluated custom_ds (1 car GT box -> mAP@0.5 == 1.0, NOT empty campus6 0.0!)
                assert runs[0].map_50 == pytest.approx(1.0, abs=1e-4)
                assert runs[0].detector_model_id == real_ft_id
                assert runs[1].map_50 == pytest.approx(1.0, abs=1e-4)
                n_row = AnalyticsRepository(session).find_latest_detector_by_name("yolov8n")
                assert n_row is not None and n_row.status == "pretrained"

            # 4. run_icca_experiments.py: multi-clip lists, weight_variant="both", and fail-fast GT guard
            c1 = "data/raw/clip_a.mp4"
            c2 = "data/raw/clip_b.mp4"
            _write_bright_clip(ws / c1, num_frames=4)
            _write_bright_clip(ws / c2, num_frames=4)
            gt1 = ws / "data" / "tracking_gt" / "clip_a" / "gt" / "gt.txt"
            gt2 = ws / "data" / "tracking_gt" / "clip_b" / "gt" / "gt.txt"
            for gp in (gt1, gt2):
                gp.parent.mkdir(parents=True, exist_ok=True)
                gp.write_text("1,1,10,10,50,50,1,3,1\n", encoding="utf-8")

            multi_plan = build_experiment_plan(
                repo_root=ws,
                experiments=["E1", "E2"],
                clip_refs=[c1, c2],
                tracking_gts=[str(gt1), str(gt2)],
                weight_variant="both",
                strict=True,
            )
            e1_steps = [s for s in multi_plan if s["experiment_code"] == "E1"]
            e2_steps = [s for s in multi_plan if s["experiment_code"] == "E2"]
            # E1 has 3 scales x 2 variants (pretrained + finetuned) = 6 steps
            assert len(e1_steps) == 6
            assert {s["weight_variant"] for s in e1_steps} == {"pretrained", "finetuned"}
            # E2 expands across both clips with paired MOT GT files
            assert len(e2_steps) == 2
            assert c1 in e2_steps[0]["argv"] and str(gt1) in e2_steps[0]["argv"]
            assert c2 in e2_steps[1]["argv"] and str(gt2) in e2_steps[1]["argv"]

            # Missing required MOT GT / count CSV / clip MUST fail fast when strict=True or --execute
            with pytest.raises(ValueError, match="tracking-gt|MOT 1.1"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E2"],
                    clip_refs=[c1],
                    tracking_gts=[],
                    strict=True,
                )
            with pytest.raises(ValueError, match="count-events-csv|count CSV"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E3"],
                    clip_refs=[c1],
                    count_events_csvs=[],
                    strict=True,
                )
            with pytest.raises(ValueError, match="clip-ref"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E4"],
                    strict=True,
                )
            with pytest.raises(ValueError, match="tracking-gt|MOT 1.1"):
                matrix_main(
                    [
                        "--experiments",
                        "E2",
                        "--clip-ref",
                        c1,
                        "--repo-root",
                        str(ws),
                        "--execute",
                        "--database-url",
                        db_url,
                    ]
                )
        finally:
            engine.dispose()

    def test_req_018_1_05_counting_rigor_mota_denominators_and_e4_telemetry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-018.1-05]` Aggregate counting accuracy + GT=0 FPs, aligned MOTA/IDSW denominators, and E4 warmup/stage timings/no-redundant-T2-stride2/NVML."""
        from video_analytics.evaluation import compute_aggregate_counting_metrics

        # 1. Counting rigor: GT has 10 cars IN (sys=10) + 0 trucks IN (sys=4 FP!)
        # Macro over GT>0 keys alone would naively report 100.0%, while aggregate reports 60.0% and flags 4 zero-GT FPs!
        cnt_summary = compute_aggregate_counting_metrics(
            expected_counts={(2, "IN"): 10, (5, "IN"): 0},
            system_counts={(2, "IN"): 10, (5, "IN"): 4, (4, "OUT"): 1},
        )
        assert cnt_summary["macro_accuracy_pct"] == pytest.approx(100.0)
        assert cnt_summary["aggregate_accuracy_pct"] == pytest.approx(50.0)  # 1 - (0+4+1)/10 = 50%
        assert cnt_summary["zero_gt_false_positive_total"] == 5
        assert cnt_summary["zero_gt_false_positives"] == {"bus:OUT": 1, "truck:IN": 4}

        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            # 2. Manual CLI --mota-gt separates CLEAR MOTA gt_detections from IDSW% gt_tracks
            rc_manual = eval_runner.main(
                [
                    "--experiment",
                    "E2",
                    "--clip-ref",
                    "data/raw/mot_test.mp4",
                    "--mota-fp",
                    "5",
                    "--mota-fn",
                    "10",
                    "--id-switches",
                    "5",
                    "--mota-gt",
                    "200",
                    "--gt-tracks",
                    "20",
                    "--database-url",
                    db_url,
                ]
            )
            assert rc_manual == 0
            with session_scope(factory) as session:
                ev_m = session.scalars(select(EvaluationRun)).one()
                # MOTA = (1 - (5+10+5)/200)*100 = 90.0%, IDSW% = (5/20)*100 = 25.0%
                assert ev_m.mota == pytest.approx(90.0, abs=1e-3)
                assert ev_m.id_switch_rate == pytest.approx(25.0, abs=1e-3)
                denoms = (ev_m.eval_params_json or {}).get("tracking_denominators") or {}
                assert denoms.get("mota_denominator") == "gt_detections"
                assert denoms.get("mota_gt_detections") == 200
                assert denoms.get("idsw_denominator") == "gt_tracks"
                assert denoms.get("gt_tracks") == 20

            # 3. E4 telemetry: warmup excluded from timing, 5 stage latencies, skip T2 & stride=2, optional NVML
            ds_dir = ws / "data" / "datasets" / "campus6"
            cv2.imwrite(str(ds_dir / "images" / "t2_unused.jpg"), np.zeros((240, 320, 3), dtype=np.uint8))
            (ds_dir / "labels" / "t2_unused.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (ds_dir / "splits" / "test.txt").write_text(
                "data/datasets/campus6/images/t2_unused.jpg\n", encoding="utf-8"
            )
            clip_rel = "data/raw/e4_bench.mp4"
            _write_bright_clip(ws / clip_rel, num_frames=10)

            import time as _time

            class _WarmupSlowFirstDetector:
                def __init__(self) -> None:
                    self.config = SimpleNamespace(conf_threshold=0.25, iou_threshold=0.45, imgsz=640)
                    self.calls = 0

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    self.calls += 1
                    if self.calls == 1:
                        # Cold-start first call (warmup!) sleeps 40ms; timed calls take <1ms
                        _time.sleep(0.04)
                    return [
                        Detection(
                            class_id=2,
                            class_name="car",
                            confidence=0.90,
                            bbox_xyxy=(40.0, 90.0, 90.0, 150.0),
                        )
                    ]

            # Mock NVML sampler cleanly so CUDA/NVML telemetry path is verified deterministically
            import video_analytics.common.hardware as hw_mod

            class _FakeNvmlSampler:
                def __init__(self, device_index: int = 0) -> None:
                    self._samples: list[tuple[float, float, float]] = []

                def __enter__(self) -> _FakeNvmlSampler:
                    return self

                def __exit__(self, *exc: object) -> None:
                    return None

                def sample(self) -> None:
                    self._samples.append((72.0, 2048.0, 8192.0))

                def summarize(self) -> dict[str, Any] | None:
                    if not self._samples:
                        return None
                    return {
                        "backend": "nvml",
                        "samples": len(self._samples),
                        "gpu_util_mean_pct": 72.0,
                        "gpu_util_p95_pct": 72.0,
                        "gpu_util_max_pct": 72.0,
                        "vram_used_max_mb": 2048.0,
                        "vram_total_mb": 8192.0,
                    }

            monkeypatch.setattr(hw_mod, "NvmlTelemetrySampler", _FakeNvmlSampler)

            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert det_m is not None and cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            det_e4 = _WarmupSlowFirstDetector()
            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            e4_rep = runner.run_all_gates(
                detector=det_e4,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E4",
            )
            # Skipped T2 (0 image calls) + skipped stride=2 (0 stride2 calls) -> exact 1 warmup + 10 timed frames = 11!
            assert det_e4.calls == 11
            assert e4_rep["gate_t2"]["skipped"] is True
            assert e4_rep["gate_t2"]["overall"]["map_50"] is None
            assert e4_rep["gate_t3"]["frames_evaluated"] == 10
            assert e4_rep["gate_t3"]["warmup_frames"] == 1
            # Cold-start 40ms warmup must NOT pollute p99 latency!
            assert e4_rep["gate_t3"]["latency_p99_ms"] < 30.0
            # All 5 pipeline stages present in stage_latencies_ms
            stages = e4_rep["gate_t3"]["stage_latencies_ms"]
            for st in ("decode", "detect", "track", "count", "store"):
                assert st in stages
                assert stages[st]["mean_ms"] >= 0.0
            # NVML GPU telemetry recorded
            gpu_tel = e4_rep["gate_t3"]["gpu_telemetry"]
            assert gpu_tel is not None
            assert gpu_tel["gpu_util_mean_pct"] == pytest.approx(72.0)

            with session_scope(factory) as session:
                ev_e4 = session.get(EvaluationRun, e4_rep["evaluation_run_id"])
                assert ev_e4 is not None
                assert ev_e4.map_50 is None
                assert ev_e4.mota is None
                assert ev_e4.avg_fps is not None and ev_e4.avg_fps > 0
                tel = (ev_e4.eval_params_json or {}).get("telemetry") or {}
                assert tel.get("warmup_frames") == 1
                assert "decode" in (tel.get("stage_latencies_ms") or {})
                assert (tel.get("gpu_telemetry") or {}).get("gpu_util_mean_pct") == pytest.approx(72.0)
        finally:
            engine.dispose()

    def test_req_018_1_06_synthetic_low_light_gamma_activates_clahe_and_hashes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-018.1-06]` --synthetic-low-light-gamma darkens bright daylight frames below threshold, triggers LAB-CLAHE, and persists provenance."""
        from video_analytics.detection.photometric import apply_synthetic_low_light

        bright = np.full((240, 320, 3), 120, dtype=np.uint8)
        assert PhotometricPreconditioner.estimate_mean_luma(bright) == pytest.approx(120.0, abs=1.0)
        dark1 = apply_synthetic_low_light(bright, gamma=2.5)
        dark2 = apply_synthetic_low_light(bright, gamma=2.5)
        assert np.array_equal(dark1, dark2)
        assert PhotometricPreconditioner.estimate_mean_luma(dark1) < 65.0

        with pytest.raises(ValueError, match="gamma"):
            apply_synthetic_low_light(bright, gamma=1.0)
        with pytest.raises(ValueError, match="gamma"):
            apply_synthetic_low_light(bright, gamma=-0.5)

        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            clip_rel = "data/raw/bright_gateA.mp4"
            _write_bright_clip(ws / clip_rel, num_frames=6, luma=120)

            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert det_m is not None and cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            class _PassDet:
                config = SimpleNamespace(conf_threshold=0.25, iou_threshold=0.45, imgsz=640)

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    return []

            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            photo = PhotometricPreconditioner(enable_low_light_clahe=True, clahe_luma_threshold=65.0)

            # Without gamma on bright luma=120 frames: LAB-CLAHE stays 100% passthrough (0 activations)
            rep_day = runner.run_all_gates(
                detector=_PassDet(),
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E4",
                photometric=photo,
                synthetic_low_light_gamma=None,
            )
            # With gamma=2.5 on bright luma=120 frames: LAB-CLAHE activates on every frame!
            rep_dark = runner.run_all_gates(
                detector=_PassDet(),
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E4",
                photometric=photo,
                synthetic_low_light_gamma=2.5,
            )
            assert rep_day["gate_t3"]["photometric_telemetry"]["clahe_activated_frames"] == 0
            assert rep_dark["gate_t3"]["photometric_telemetry"]["clahe_activated_frames"] == 6
            assert rep_day["config_hash"] != rep_dark["config_hash"]

            with session_scope(factory) as session:
                ev_dark = session.get(EvaluationRun, rep_dark["evaluation_run_id"])
                assert ev_dark is not None
                params = ev_dark.eval_params_json or {}
                assert params.get("synthetic_low_light_gamma") == pytest.approx(2.5)
                assert (params.get("telemetry") or {}).get("clahe_activated_frames") == 6

            # CLI flag --synthetic-low-light-gamma and --disable-clahe ablation pass through cleanly
            class _FakeCLIYolo:
                def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
                    self.config = config

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    return []

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakeCLIYolo)
            rc_on = eval_runner.main(
                [
                    "--experiment",
                    "E4",
                    "--auto-eval",
                    "--clip-ref",
                    clip_rel,
                    "--synthetic-low-light-gamma",
                    "2.5",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            rc_off = eval_runner.main(
                [
                    "--experiment",
                    "E4",
                    "--auto-eval",
                    "--clip-ref",
                    clip_rel,
                    "--synthetic-low-light-gamma",
                    "2.5",
                    "--disable-clahe",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc_on == 0 and rc_off == 0
            with session_scope(factory) as session:
                all_runs = list(
                    session.scalars(select(EvaluationRun).order_by(EvaluationRun.run_id.asc()))
                )
                run_on, run_off = all_runs[-2], all_runs[-1]
                assert run_on.config_hash != run_off.config_hash
                assert (run_on.eval_params_json or {}).get("telemetry", {}).get("clahe_activated_frames") == 6
                assert (run_off.eval_params_json or {}).get("telemetry", {}).get("clahe_activated_frames") == 0

                summary_rows = summarize_experiment_runs(session, experiment_code="E4")
                assert any(r.get("synthetic_low_light_gamma") == pytest.approx(2.5) for r in summary_rows)
        finally:
            engine.dispose()

    def test_req_018_1_04_06_cli_finetuned_yaml_path_dark_t2_and_multiclip_execute_e2e(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End-to-end regressions: CLI finetuned disambiguation, external dataset YAML path/split, dark T2 CLAHE, relative sidecars, and multi-clip E1-E4 --execute."""
        from scripts.run_icca_experiments import build_experiment_plan, main as matrix_main

        ws, db_url, engine, factory = _setup_workspace(tmp_path)
        try:
            # 1. External YAML in configs/ pointing to path: data/datasets/campus6_ext with custom test split + dark night image (luma=30)
            ext_ds = ws / "data" / "datasets" / "campus6_ext"
            for sub in ("images", "labels", "splits"):
                (ext_ds / sub).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(ext_ds / "images" / "night_001.jpg"),
                np.full((320, 320, 3), 30, dtype=np.uint8),
            )
            (ext_ds / "labels" / "night_001.txt").write_text(
                "0 0.5000 0.5000 0.2500 0.2500\n", encoding="utf-8"
            )
            (ext_ds / "splits" / "test_night.txt").write_text(
                "data/datasets/campus6_ext/images/night_001.jpg\n", encoding="utf-8"
            )
            ext_yaml_rel = "configs/ext_campus6.yaml"
            (ws / ext_yaml_rel).write_text(
                "path: data/datasets/campus6_ext\ntrain: splits/train.txt\n"
                "val: splits/val.txt\ntest: splits/test_night.txt\n"
                "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
                encoding="utf-8",
            )

            # 2. CLI-trained fine-tuned model (training_job_id=None!) must NEVER be misclassified as pretrained
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                pre_s = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert pre_s is not None and cam is not None
                pre_s_id, cam_id = int(pre_s.model_id), int(cam.camera_id)

                cli_ft_rel = "models/weights/yolov8s_campus6.pt"
                (ws / cli_ft_rel).parent.mkdir(parents=True, exist_ok=True)
                (ws / cli_ft_rel).write_bytes(b"cli-finetuned-pt")
                cli_ft = repo.upsert_trained_model_version(
                    scale="yolov8s",
                    version="campus6-cli-v1",
                    weights_path=cli_ft_rel,
                    train_meta={
                        "scale": "yolov8s",
                        "epochs": 50,
                        "data_yaml": ext_yaml_rel,
                        "dry_run": False,
                    },
                    training_job_id=None,
                    create_new_version=True,
                )
                cli_ft_id = int(cli_ft.model_id)

                got_ft = repo.find_latest_detector_by_name(
                    "yolov8s", exclude_dry_run=True, repo_root=ws, weight_variant="finetuned"
                )
                got_pre = repo.find_latest_detector_by_name(
                    "yolov8s", exclude_dry_run=True, repo_root=ws, weight_variant="pretrained"
                )
                assert got_ft is not None and int(got_ft.model_id) == cli_ft_id
                assert got_pre is not None and int(got_pre.model_id) == pre_s_id

            # 3. GateEvaluationRunner with external YAML resolves path + custom split AND applies LAB-CLAHE on real dark T2 image (gamma=None)
            class _PersonDet:
                config = SimpleNamespace(conf_threshold=0.25, iou_threshold=0.45, imgsz=640)

                def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
                    return [
                        Detection(
                            class_id=0,
                            class_name="person",
                            confidence=0.95,
                            bbox_xyxy=(120.0, 120.0, 200.0, 200.0),
                        )
                    ]

            gr = GateEvaluationRunner(
                session_factory=factory,
                repo_root=ws,
                dataset_yaml_rel=ext_yaml_rel,
            )
            assert gr.dataset_rel_dir == "data/datasets/campus6_ext"
            dark_rep = gr.run_all_gates(
                detector=_PersonDet(),
                detector_model_id=cli_ft_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
                experiment_code="E1",
                photometric=PhotometricPreconditioner(
                    enable_low_light_clahe=True, clahe_luma_threshold=65.0
                ),
                synthetic_low_light_gamma=None,
            )
            assert dark_rep["gate_t2"]["overall"]["map_50"] == pytest.approx(1.0, abs=1e-4)
            assert dark_rep["gate_t2"]["photometric_telemetry"]["frames_evaluated"] == 1
            assert dark_rep["gate_t2"]["photometric_telemetry"]["clahe_activated_frames"] == 1

            # 4. Multi-clip sidecar guards + relative --tracking-gt / --count-events-csv + E1..E4 --execute end-to-end
            c1_rel = "data/raw/clip_one.mp4"
            c2_rel = "data/raw/clip_two.mp4"
            _write_bright_clip(ws / c1_rel, num_frames=4)
            _write_bright_clip(ws / c2_rel, num_frames=4)

            mot_dir = ws / "data" / "tracking_gt"
            gt1 = mot_dir / "clip_one" / "gt" / "gt.txt"
            gt1.parent.mkdir(parents=True, exist_ok=True)
            gt1.write_text("1,1,10,10,50,50,1,1,1\n", encoding="utf-8")
            # Stray root gt.txt must NOT silently satisfy missing clip_two!
            (mot_dir / "gt.txt").write_text("1,99,10,10,50,50,1,1,1\n", encoding="utf-8")

            # Guard A: Single GT file cannot be silently reused across 2 distinct clips
            with pytest.raises(ValueError, match="Refusing to reuse single"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E2"],
                    clip_refs=[c1_rel, c2_rel],
                    tracking_gts=[str(gt1)],
                    strict=True,
                )

            # Guard B: Directory stem match must reject missing clip_two even if root gt.txt exists
            with pytest.raises(ValueError, match="Missing mot sidecar for clip"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E2"],
                    clip_refs=[c1_rel, c2_rel],
                    tracking_gts=["data/tracking_gt"],
                    strict=True,
                )

            # Guard C: Invalid gamma rejected eagerly in build_experiment_plan
            with pytest.raises(ValueError, match="gamma"):
                build_experiment_plan(
                    repo_root=ws,
                    experiments=["E4"],
                    synthetic_low_light_gamma=1.0,
                )

            # Now create clip_two GT and both count CSVs under repo-relative dirs
            gt2 = mot_dir / "clip_two" / "gt" / "gt.txt"
            gt2.parent.mkdir(parents=True, exist_ok=True)
            gt2.write_text("1,1,10,10,50,50,1,1,1\n", encoding="utf-8")

            cnt_dir = ws / "data" / "datasets" / "campus6" / "counts"
            cnt_dir.mkdir(parents=True, exist_ok=True)
            for stem in ("clip_one", "clip_two"):
                (cnt_dir / f"{stem}.csv").write_text(
                    f"clip_id,t_sec,line_id,class,direction\n{stem},0.20,1,person,IN\n",
                    encoding="utf-8",
                )

            # Guard D: Repo-confinement for --clip-ref and explicit --weights-path validation/override in runner.py
            with pytest.raises(ValueError, match="repo-relative|repo_root"):
                eval_runner.main(
                    [
                        "--experiment",
                        "E4",
                        "--auto-eval",
                        "--clip-ref",
                        "/etc/hosts",
                        "--repo-root",
                        str(ws),
                        "--database-url",
                        db_url,
                    ]
                )

            with pytest.raises(FileNotFoundError, match="--weights-path"):
                eval_runner.main(
                    [
                        "--experiment",
                        "E4",
                        "--auto-eval",
                        "--clip-ref",
                        c1_rel,
                        "--weights-path",
                        "models/weights/does_not_exist_custom.pt",
                        "--repo-root",
                        str(ws),
                        "--database-url",
                        db_url,
                    ]
                )

            # DatasetRepository.get_or_create_dataset_by_yaml must never collide on (campus6, v1.0) when evaluating a 2nd YAML!
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                ds_a = repo.get_or_create_dataset_by_yaml("data/datasets/campus6/data.yaml")
                ds_b = repo.get_or_create_dataset_by_yaml(ext_yaml_rel)
                assert int(ds_a.dataset_id) != int(ds_b.dataset_id)
                assert ds_a.data_yaml_path == "data/datasets/campus6/data.yaml"
                assert ds_b.data_yaml_path == ext_yaml_rel

            class _FakeE2EYolo:
                def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
                    self.config = config

                def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
                    return [
                        Detection(
                            class_id=0,
                            class_name="person",
                            confidence=0.95,
                            bbox_xyxy=(120.0, 120.0, 200.0, 200.0),
                        )
                    ]

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakeE2EYolo)

            # Execute full E1,E2,E3,E4 multi-clip matrix with directory stem matching and repo-relative paths!
            rc_mat = matrix_main(
                [
                    "--experiments",
                    "E1,E2,E3,E4",
                    "--dataset-yaml",
                    ext_yaml_rel,
                    "--clip-ref",
                    c1_rel,
                    "--clip-ref",
                    c2_rel,
                    "--tracking-gt",
                    "data/tracking_gt",
                    "--count-events-csv",
                    "data/datasets/campus6/counts",
                    "--weight-variant",
                    "pretrained",
                    "--no-thesis-gate",
                    "--export-dir",
                    "exports/icca_e2e",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                    "--execute",
                ]
            )
            assert rc_mat == 0

            # Final step is E4 (skipped T2), yet sibling per_class & confusion_matrix .tex MUST be emitted from E1!
            main_tex = ws / "exports" / "icca_e2e" / "e1_e4_summary.tex"
            pc_tex = ws / "exports" / "icca_e2e" / "e1_e4_summary_per_class.tex"
            cm_tex = ws / "exports" / "icca_e2e" / "e1_e4_summary_confusion_matrix.tex"
            main_csv = ws / "exports" / "icca_e2e" / "e1_e4_summary.csv"
            assert main_tex.is_file() and r"\begin{table*}[t]" in main_tex.read_text(encoding="utf-8")
            assert pc_tex.is_file() and "person & 1.000" in pc_tex.read_text(encoding="utf-8")
            assert cm_tex.is_file() and "background" in cm_tex.read_text(encoding="utf-8")
            assert main_csv.is_file() and "aggregate_counting_accuracy_pct" in main_csv.read_text(encoding="utf-8")

            with session_scope(factory) as session:
                all_runs = list(session.scalars(select(EvaluationRun).order_by(EvaluationRun.run_id.asc())))
                e2_runs = [r for r in all_runs if r.experiment_code == "E2"]
                e3_runs = [r for r in all_runs if r.experiment_code == "E3"]
                e4_runs = [r for r in all_runs if r.experiment_code == "E4"]
                assert len(e2_runs) == 2
                assert len(e3_runs) == 4  # 2 clips x 2 anchor modes
                assert len(e4_runs) == 2
                # E2, E3, E4 skipped redundant T2 -> honest map_50 is None!
                assert all(r.map_50 is None for r in (*e2_runs, *e3_runs, *e4_runs))
        finally:
            engine.dispose()
